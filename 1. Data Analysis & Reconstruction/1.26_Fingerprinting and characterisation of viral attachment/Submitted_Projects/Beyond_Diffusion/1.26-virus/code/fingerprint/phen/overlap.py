"""Recurring-phenotype comparison across clustering configurations (B9).

Applied ON DEMAND to a shortlist, never exhaustively to every cluster of every
model. Two clusters carrying the same numerical label in different models are
not assumed to be the same phenotype, and one phenotype is allowed to split
into several finer subclusters elsewhere.

Models fitted on different eligible populations are compared only on the
trajectory ids they share, and the coverage of that shared set is reported
with every similarity so a high Jaccard on a small overlap cannot be mistaken
for agreement.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import NOISE


def members(labels: pd.Series, cluster) -> pd.Index:
    lab = labels.astype(object)
    lab = lab.where(lab != -1, NOISE).astype(str)
    return lab.index[lab == str(cluster)]


def compare_pair(labels_a: pd.Series, cluster_a, labels_b: pd.Series, cluster_b,
                 profile_a: pd.Series | None = None,
                 profile_b: pd.Series | None = None,
                 profile_cols: list | None = None) -> dict:
    """Membership, physical and biological similarity of two shortlisted clusters."""
    shared_pop = labels_a.index.intersection(labels_b.index)
    A = members(labels_a, cluster_a)
    B = members(labels_b, cluster_b)
    As, Bs = A.intersection(shared_pop), B.intersection(shared_pop)
    inter = len(As.intersection(Bs))
    union = len(As.union(Bs))
    out = {
        "n_members_a": len(A), "n_members_b": len(B),
        "n_shared_population": len(shared_pop),
        "coverage_a_in_shared_population": len(As) / len(A) if len(A) else np.nan,
        "coverage_b_in_shared_population": len(Bs) / len(B) if len(B) else np.nan,
        "n_intersection": inter,
        "jaccard": inter / union if union else np.nan,
        "overlap_a_in_b": inter / len(As) if len(As) else np.nan,
        "overlap_b_in_a": inter / len(Bs) if len(Bs) else np.nan,
    }
    out["one_contains_the_other"] = bool(
        max(out["overlap_a_in_b"] or 0, out["overlap_b_in_a"] or 0) >= 0.90
        and out["jaccard"] < 0.90)
    if profile_a is not None and profile_b is not None and profile_cols:
        cols = [c for c in profile_cols
                if c in profile_a.index and c in profile_b.index]
        va = pd.to_numeric(profile_a[cols], errors="coerce").to_numpy(float)
        vb = pd.to_numeric(profile_b[cols], errors="coerce").to_numpy(float)
        ok = np.isfinite(va) & np.isfinite(vb)
        if ok.sum() >= 3:
            out["profile_spearman"] = float(
                pd.Series(va[ok]).corr(pd.Series(vb[ok]), method="spearman"))
            # scale-free agreement on the median profile
            sc = np.abs(np.concatenate([va[ok], vb[ok]])).max() or 1.0
            out["profile_mean_abs_relative_difference"] = float(
                np.mean(np.abs(va[ok] - vb[ok])) / sc)
            out["n_profile_variables"] = int(ok.sum())
    return out


def compare_shortlist(shortlist: pd.DataFrame, label_loader,
                      profiles: pd.DataFrame | None = None,
                      profile_cols: list | None = None) -> pd.DataFrame:
    """All pairs within a shortlist of (model_id, cluster) rows.

    `label_loader(model_id) -> pd.Series` is supplied by the caller and is
    expected to cache; the shortlist is assumed small.
    """
    rows = []
    S = shortlist[["model_id", "cluster"]].drop_duplicates().reset_index(drop=True)
    cache = {}
    prof = profiles.set_index(["model_id", "cluster"]) if profiles is not None else None
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            a, b = S.iloc[i], S.iloc[j]
            for m in (a.model_id, b.model_id):
                if m not in cache:
                    cache[m] = label_loader(m)
            pa = pb = None
            if prof is not None:
                ka, kb = (a.model_id, str(a.cluster)), (b.model_id, str(b.cluster))
                pa = prof.loc[ka] if ka in prof.index else None
                pb = prof.loc[kb] if kb in prof.index else None
            rows.append({
                "model_a": a.model_id, "cluster_a": a.cluster,
                "model_b": b.model_id, "cluster_b": b.cluster,
                **compare_pair(cache[a.model_id], a.cluster,
                               cache[b.model_id], b.cluster,
                               pa, pb, profile_cols)})
    return pd.DataFrame(rows)


def enrichment_agreement(contrasts: pd.DataFrame, shortlist: pd.DataFrame,
                         contrast: str, regime: str = "common_setting") -> pd.DataFrame:
    """Direction and magnitude of the biological enrichment of each shortlisted
    cluster, so that recurrence can be judged biologically as well as by
    membership."""
    C = contrasts[(contrasts.contrast == contrast) & (contrasts.regime == regime)]
    key = shortlist[["model_id", "cluster"]].drop_duplicates()
    M = key.merge(C[["model_id", "cluster", "diff_well_pp", "diff_trajectory_pp",
                     "log2_prevalence_ratio_haldane",
                     "frac_well_pairs_same_direction"]],
                  on=["model_id", "cluster"], how="left")
    M["enrichment_direction"] = np.sign(M.diff_well_pp)
    return M
