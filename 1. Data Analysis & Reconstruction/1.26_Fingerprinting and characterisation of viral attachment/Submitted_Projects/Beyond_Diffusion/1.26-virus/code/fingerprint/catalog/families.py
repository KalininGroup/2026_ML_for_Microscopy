"""Task 4 - recurring phenotype families.

The shortlist contains many rediscoveries of the same motion phenotype by
different models.  They are grouped using *membership* and *motion*, never
biological prevalence alone: two clusters that contain different trajectories
and behave differently are distinct phenotypes even when their condition
profiles happen to look alike.

Membership comparison uses a sparse boolean matrix over the shared eligible
trajectories of the primary population, so the cost is one sparse product for
the whole shortlist rather than a pairwise scan over 660 models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .config import (CONTAINMENT_THRESHOLD, JACCARD_DEFAULT,
                     MIN_PROFILE_CORRELATION)


def membership_matrix(shortlist: pd.DataFrame, labels_of, pop_ids: pd.Index
                      ) -> tuple:
    """Sparse (n_trajectories x n_candidates) boolean membership matrix.

    Returns (matrix, candidate keys, coverage per candidate).  `labels_of` is
    a callable (family, model_id, analysis) -> Series of cluster labels.
    """
    pos = pd.Series(np.arange(len(pop_ids)), index=pop_ids)
    rows, cols, keys, cover = [], [], [], []
    cache = {}
    for j, r in enumerate(shortlist.itertuples(index=False)):
        mk = (r.family, r.model_id, r.analysis)
        if mk not in cache:
            cache[mk] = labels_of(*mk).astype(str)
        lab = cache[mk]
        idx = lab.index[lab.to_numpy() == str(r.cluster)]
        idx = idx.intersection(pop_ids)
        p = pos.reindex(idx).dropna().to_numpy(int)
        rows.append(p)
        cols.append(np.full(p.size, j))
        keys.append({"family": r.family, "model_id": r.model_id,
                     "analysis": r.analysis, "cluster": str(r.cluster),
                     "n_members_primary": int(p.size)})
        # eligible population of this model inside the primary population
        cover.append(int(len(lab.index.intersection(pop_ids))))
    if not rows:
        return None, pd.DataFrame(), np.array([])
    R = np.concatenate(rows) if len(rows) else np.array([], int)
    C = np.concatenate(cols) if len(cols) else np.array([], int)
    M = sparse.csc_matrix((np.ones(R.size, np.int32), (R, C)),
                          shape=(len(pop_ids), len(shortlist)))
    K = pd.DataFrame(keys)
    K["eligible_population"] = cover
    return M, K, np.asarray(cover)


def overlap_matrices(M: sparse.csc_matrix, K: pd.DataFrame) -> dict:
    """Jaccard, both directional overlaps and shared-population coverage."""
    I = (M.T @ M).toarray().astype(float)      # intersections
    n = np.asarray(M.sum(axis=0)).ravel().astype(float)
    union = n[:, None] + n[None, :] - I
    with np.errstate(invalid="ignore", divide="ignore"):
        J = np.where(union > 0, I / union, 0.0)
        A_in_B = np.where(n[:, None] > 0, I / n[:, None], np.nan)
        B_in_A = np.where(n[None, :] > 0, I / n[None, :], np.nan)
    # fraction of the primary population that the two candidates can both
    # describe (their models may have different eligibility)
    e = K.eligible_population.to_numpy(float)
    shared_pop = np.minimum(e[:, None], e[None, :]) / np.maximum(
        np.maximum(e[:, None], e[None, :]), 1)
    return {"jaccard": J, "a_in_b": A_in_B, "b_in_a": B_in_A,
            "containment": np.maximum(A_in_B, B_in_A),
            "shared_population_coverage": shared_pop, "intersection": I,
            "size": n}


def profile_similarity(shortlist: pd.DataFrame, cols: list) -> np.ndarray:
    """Spearman-style correlation between z-scored motion profile vectors."""
    V = shortlist.reindex(columns=cols).to_numpy(float)
    R = pd.DataFrame(V).rank(axis=0).to_numpy(float)   # rank across candidates
    R = np.where(np.isfinite(V), R, np.nan)
    Rc = R - np.nanmean(R, axis=0, keepdims=True)
    sd = np.nanstd(Rc, axis=0, keepdims=True)
    Z = np.divide(Rc, sd, out=np.zeros_like(Rc), where=sd > 0)
    Z = np.nan_to_num(Z)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = Z @ Z.T
        nrm = np.sqrt(np.diag(num))
        S = num / np.outer(np.maximum(nrm, 1e-12), np.maximum(nrm, 1e-12))
    return np.clip(S, -1, 1)


def combined_similarity(O: dict, Sprof: np.ndarray,
                        min_profile_corr: float = MIN_PROFILE_CORRELATION,
                        containment: float = CONTAINMENT_THRESHOLD
                        ) -> np.ndarray:
    """Membership similarity gated by motion-profile agreement.

    Asymmetric containment is admitted at a discount, because that is how one
    phenotype in a coarse model appears as several subclusters in a finer one;
    but it can never outrank a genuine symmetric overlap.  Candidates whose
    motion profiles disagree are given zero similarity regardless of how many
    trajectories they share, so physically distinct phenotypes are never
    merged.
    """
    S = np.maximum(O["jaccard"], np.where(O["containment"] >= containment,
                                          0.75 * O["containment"], 0.0))
    S = np.where(Sprof >= min_profile_corr, S, 0.0)
    S = np.clip((S + S.T) / 2, 0, 1)
    np.fill_diagonal(S, 1.0)
    return S


def build_families(O: dict, Sprof: np.ndarray, jaccard: float,
                   min_profile_corr: float = MIN_PROFILE_CORRELATION,
                   containment: float = CONTAINMENT_THRESHOLD) -> np.ndarray:
    """Average-linkage grouping on the combined similarity.

    Average linkage is used rather than connected components: a component rule
    chains, so one large cluster that happens to contain many small ones drags
    unrelated phenotypes into a single family.  Average linkage requires a
    candidate to resemble the family as a whole.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    S = combined_similarity(O, Sprof, min_profile_corr, containment)
    n = S.shape[0]
    if n < 2:
        return np.zeros(n, int)
    D = squareform(np.clip(1.0 - S, 0, 1), checks=False)
    Z = linkage(D, method="average")
    return fcluster(Z, t=1.0 - jaccard, criterion="distance") - 1


def threshold_sensitivity(O: dict, Sprof: np.ndarray, grid: list) -> pd.DataFrame:
    rows = []
    for t in grid:
        lab = build_families(O, Sprof, t)
        sizes = pd.Series(lab).value_counts()
        rows.append({"jaccard_threshold": t, "n_families": int(sizes.size),
                     "largest_family": int(sizes.iloc[0]),
                     "n_singletons": int((sizes == 1).sum()),
                     "median_family_size": float(sizes.median())})
    return pd.DataFrame(rows)


def family_agreement(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Rand-style agreement between two family partitions of the shortlist."""
    n = len(labels_a)
    if n < 2:
        return np.nan
    A = labels_a[:, None] == labels_a[None, :]
    B = labels_b[:, None] == labels_b[None, :]
    iu = np.triu_indices(n, 1)
    return float((A[iu] == B[iu]).mean())


def choose_representatives(shortlist: pd.DataFrame, O: dict,
                           family: np.ndarray) -> pd.DataFrame:
    """One representative per family, on several explicit criteria.

    Recurrence across models is recorded but is NOT treated as independent
    biological validation: the models share descriptors, preprocessing and
    trajectories, so rediscovery is expected.
    """
    d = shortlist.copy().reset_index(drop=True)
    d["family_index"] = family
    J = O["jaccard"]
    reps = []
    for fid, g in d.groupby("family_index"):
        ix = g.index.to_numpy()
        # representative membership: highest mean Jaccard to the rest
        centr = J[np.ix_(ix, ix)].mean(axis=1) if len(ix) > 1 else np.array([1.0])
        sc = pd.DataFrame({
            "centrality": centr,
            "silhouette": g.get("silhouette", pd.Series(np.nan, index=ix)).to_numpy(float),
            "well_consistency": g.well_consistency.to_numpy(float),
            "support": g.n_movies_present_total.to_numpy(float),
            "clean": (~g.technical_quality_flag.fillna(False)).to_numpy(float),
            "range": g.prevalence_range_pp.to_numpy(float),
        }, index=ix)
        rank = (sc.rank(pct=True).fillna(0.0)
                * np.array([2.0, 1.0, 1.0, 1.0, 1.5, 1.0]))
        # NOTE: this is a tie-break ordering WITHIN an already-formed family,
        # not a selection score across phenotypes; the catalogue reports every
        # member of every family alongside its representative.
        best = int(rank.sum(axis=1).idxmax())
        row = d.loc[best].to_dict()
        row.update({
            "family_index": int(fid),
            "family_size": int(len(ix)),
            "family_n_models": int(g.model_id.nunique()),
            "family_n_representations": int(g.representation.nunique()),
            "family_n_algorithms": int(g.algorithm.nunique()),
            "family_n_model_families": int(g.family.nunique()),
            "family_strategies": "+".join(sorted(set(g.strategy))),
            "family_mean_jaccard": float(centr.mean()),
            "family_members": ";".join(
                f"{r.family}/{r.model_id}/{r.cluster}"
                for r in g.itertuples(index=False)),
        })
        reps.append(row)
    R = pd.DataFrame(reps).sort_values("family_size", ascending=False)
    R["phenotype_family_id"] = [f"PF{i:02d}" for i in range(1, len(R) + 1)]
    return R
