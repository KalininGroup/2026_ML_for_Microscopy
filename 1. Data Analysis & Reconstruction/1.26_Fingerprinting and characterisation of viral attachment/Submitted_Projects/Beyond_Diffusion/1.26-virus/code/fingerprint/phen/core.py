"""Core aggregation for cluster-specific phenotype discovery.

Efficiency principle (request B11): for every model the trajectory labels are
reduced ONCE to a (movie x cluster) count matrix. Every prevalence, support,
enrichment, consistency and reproducibility measure in the module is derived
from that single small aggregate. Spot-level data is never read.

Replicate structure. Movies are nested in wells and wells in sessions. The
three weightings are always kept separate and never silently pooled:

    trajectory-weighted   sum of counts / sum of denominators
    equal-movie-weighted  mean over movies of the per-movie proportion
    equal-well-weighted   mean over wells of the per-well proportion

HDBSCAN. Unassigned points are carried as an explicit ``noise`` category in
the primary tables so that variation in the unassigned fraction cannot hide
inside a renormalisation. Conditional (assigned-only) values are reported in
parallel columns. ``noise`` is flagged and is never a discovered phenotype.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (ACQ_TABLE, HALDANE_PSEUDOCOUNT, INFERRED_EXTENT_UM,
                     NOISE, SETTING_OF_RATE, SUPPORT)

MOVIE_COLS = ["well_id", "session", "replicate", "cell_line", "virus",
              "variant", "virus_state", "cell_condition", "condition",
              "acq_window", "inoculum_uL", "setting", "experiment"]


# ======================================================================= data
@dataclass
class Dataset:
    """One training population and the clustering outputs fitted on it."""

    name: str
    out_dir: Path
    meta: pd.DataFrame = field(repr=False)
    movies: pd.DataFrame = field(repr=False)
    master: pd.DataFrame = field(repr=False)

    @property
    def n_traj(self) -> int:
        return len(self.meta)


def _attach_setting(meta: pd.DataFrame) -> pd.DataFrame:
    if "setting" in meta.columns:
        return meta
    A = pd.read_csv(ACQ_TABLE)
    A["setting"] = A.frame_interval_nominal_ms.map(SETTING_OF_RATE).fillna("unknown")
    out = meta.join(A.set_index("movie_id")[["setting"]], on="movie_id")
    out["setting"] = out.setting.fillna("unknown")
    return out


def build_dataset(out_dir: Path, name: str) -> Dataset:
    """Assemble the metadata and model inventory for one clustering output dir."""
    out_dir = Path(out_dir)
    meta = pd.read_parquet(out_dir / "features" / "trajectory_metadata.parquet")
    meta = _attach_setting(meta)
    meta["day"] = meta.replicate.astype(str)
    meta["inferred_extent_um"] = meta.setting.map(INFERRED_EXTENT_UM)

    cols = [c for c in MOVIE_COLS if c in meta.columns]
    movies = meta.groupby("movie_id")[cols].first()
    movies["day"] = movies.replicate.astype(str)
    movies["n_traj_population"] = meta.groupby("movie_id").size()
    movies["n_multistate_population"] = (
        meta.assign(_m=meta.is_multistate.astype(bool))
            .groupby("movie_id")._m.sum())

    master = model_inventory(out_dir)
    return Dataset(name=name, out_dir=out_dir, meta=meta, movies=movies,
                   master=master)


def model_inventory(out_dir: Path) -> pd.DataFrame:
    """Every saved partition in a clustering output directory."""
    out_dir = Path(out_dir)
    rows = []
    for sub, analysis in (("clustering/labels", "global"),
                          ("multistate/labels", "multi_state")):
        d = out_dir / sub
        if not d.exists():
            continue
        for p in sorted(d.glob("*.parquet")):
            rows.append({"model_id": p.stem, "analysis": analysis,
                         "labels_path": str(p)})
    M = pd.DataFrame(rows)
    if M.empty:
        return M
    # metrics, where the pipeline wrote them
    for f, analysis in ((out_dir / "clustering" / "model_comparison_master.csv", "global"),
                        (out_dir / "multistate" / "multistate_model_comparison.csv",
                         "multi_state")):
        if not f.exists():
            continue
        A = pd.read_csv(f)
        keep = [c for c in ["model_id", "representation", "algorithm", "k",
                            "n_clusters", "silhouette", "screening_status",
                            "noise_fraction", "min_cluster_prevalence",
                            "n_components", "bic", "davies_bouldin",
                            "calinski_harabasz"] if c in A.columns]
        A = A[keep].drop_duplicates("model_id")
        M = M.merge(A, on="model_id", how="left", suffixes=("", "_dup"))
        M = M[[c for c in M.columns if not c.endswith("_dup")]]
    return M


# =============================================================== count matrix
@dataclass
class ModelCounts:
    """(movie x cluster) counts for one partition, plus the denominators."""

    model_id: str
    analysis: str
    C: pd.DataFrame = field(repr=False)        # movies x clusters, counts
    tot: pd.Series = field(repr=False)         # labelled trajectories per movie
    tot_assigned: pd.Series = field(repr=False)   # excluding the noise category
    tot_population: pd.Series = field(repr=False)  # parent population per movie
    clusters: list = field(default_factory=list)
    has_noise: bool = False

    @property
    def n_labelled(self) -> int:
        return int(self.tot.sum())


def model_counts(model_id: str, analysis: str, labels: pd.Series,
                 ds: Dataset) -> ModelCounts:
    """Reduce one partition to its (movie x cluster) count matrix."""
    # when the evaluation population is a restriction of the training
    # population, only the shared trajectories are counted
    lab = labels.reindex(labels.index.intersection(ds.meta.index))
    lab = lab.astype(object)
    lab = lab.where(lab != -1, NOISE).astype(str)
    mv = ds.meta.loc[lab.index, "movie_id"].astype(str)
    C = pd.crosstab(mv, lab)
    C = C.reindex(index=ds.movies.index, fill_value=0)
    clusters = list(C.columns)
    has_noise = NOISE in clusters
    tot = C.sum(axis=1)
    tot_assigned = tot - (C[NOISE] if has_noise else 0)
    return ModelCounts(model_id=model_id, analysis=analysis, C=C, tot=tot,
                       tot_assigned=tot_assigned,
                       tot_population=ds.movies.n_traj_population,
                       clusters=clusters, has_noise=has_noise)


def load_model(row, ds: Dataset) -> ModelCounts:
    lab = pd.read_parquet(row.labels_path)["cluster"]
    return model_counts(row.model_id, row.analysis, lab, ds)


# ================================================================== support
def support_table(mc: ModelCounts, ds: Dataset) -> pd.DataFrame:
    """Observational support for every cluster of one model (request B2)."""
    C, mv = mc.C, ds.movies
    n = C.sum(axis=0)
    rows = []
    for cl in mc.clusters:
        col = C[cl]
        present = col[col > 0]
        tot_cl = float(col.sum())
        if tot_cl > 0:
            by_well = col.groupby(mv.well_id).sum()
            by_sess = col.groupby(mv.session).sum()
            max_movie_share = float(col.max() / tot_cl)
            max_well_share = float(by_well.max() / tot_cl)
            n_wells = int((by_well > 0).sum())
            n_sessions = int((by_sess > 0).sum())
        else:
            max_movie_share = max_well_share = np.nan
            n_wells = n_sessions = 0
        rows.append({
            "model_id": mc.model_id, "analysis": mc.analysis, "cluster": cl,
            "is_noise_category": cl == NOISE,
            "n_trajectories": int(tot_cl),
            "prevalence_population": tot_cl / max(mc.n_labelled, 1),
            "prevalence_of_parent_population": tot_cl / max(int(mc.tot_population.sum()), 1),
            "n_movies_present": int(len(present)),
            "n_movies_total": int((mc.tot > 0).sum()),
            "frac_movies_present": float((col > 0).sum() / max((mc.tot > 0).sum(), 1)),
            "n_wells_present": n_wells,
            "n_sessions_present": n_sessions,
            "max_single_movie_share": max_movie_share,
            "max_single_well_share": max_well_share,
        })
    S = pd.DataFrame(rows)
    S["support_ok"] = (
        (S.n_trajectories >= SUPPORT["min_traj_cluster"])
        & (S.n_movies_present >= SUPPORT["min_movies_cluster"])
        & (S.n_wells_present >= SUPPORT["min_wells_cluster"])
        & (S.max_single_movie_share <= SUPPORT["max_single_movie_share"])
        & (S.max_single_well_share <= SUPPORT["max_single_well_share"]))
    S["single_movie_dominated"] = S.max_single_movie_share > SUPPORT["max_single_movie_share"]
    S["single_well_dominated"] = S.max_single_well_share > SUPPORT["max_single_well_share"]
    return S


# =============================================================== prevalence
def prevalence_table(mc: ModelCounts, ds: Dataset, by: str) -> pd.DataFrame:
    """Cluster prevalence per level of `by`, in all three weightings."""
    mv = ds.movies
    if by not in mv.columns and by != "movie_id":
        return pd.DataFrame()
    key = mv.index.to_series() if by == "movie_id" else mv[by].astype(str)

    C, tot = mc.C, mc.tot
    pm = C.div(tot.replace(0, np.nan), axis=0)          # per-movie proportions
    gn = C.groupby(key).sum()
    gd = tot.groupby(key).sum()
    p_traj = gn.div(gd.replace(0, np.nan), axis=0)
    p_mov_mean = pm.groupby(key).mean()
    p_mov_med = pm.groupby(key).median()
    p_mov_q25 = pm.groupby(key).quantile(.25)
    p_mov_q75 = pm.groupby(key).quantile(.75)
    n_mov = tot.groupby(key).apply(lambda s: int((s > 0).sum()))
    n_mov_with = (C > 0).groupby(key).sum()

    # equal-well weighting: per-well trajectory-weighted first, then averaged
    wn = C.groupby(mv.well_id).sum()
    wd = tot.groupby(mv.well_id).sum()
    pw = wn.div(wd.replace(0, np.nan), axis=0)
    well_key = mv.groupby("well_id")[by].first().astype(str) if by != "movie_id" \
        else None
    if well_key is not None:
        p_well_mean = pw.groupby(well_key).mean()
        p_well_sd = pw.groupby(well_key).std(ddof=1)
        p_well_min = pw.groupby(well_key).min()
        p_well_max = pw.groupby(well_key).max()
        n_wells = pw.groupby(well_key).size()
    else:
        p_well_mean = p_well_sd = p_well_min = p_well_max = None

    # unconditional denominator (parent population), for multi-state models
    gd_pop = mc.tot_population.groupby(key).sum()
    p_uncond = gn.div(gd_pop.replace(0, np.nan), axis=0)
    gd_assigned = mc.tot_assigned.groupby(key).sum()
    p_cond = gn.div(gd_assigned.replace(0, np.nan), axis=0)

    out = []
    for cl in mc.clusters:
        d = pd.DataFrame({
            "group": p_traj.index.astype(str),
            "n": gn[cl].to_numpy(),
            "denominator_labelled": gd.to_numpy(),
            "denominator_parent_population": gd_pop.reindex(gd.index).to_numpy(),
            "denominator_assigned": gd_assigned.reindex(gd.index).to_numpy(),
            "p_trajectory_weighted": p_traj[cl].to_numpy(),
            "p_conditional_on_assigned": p_cond[cl].to_numpy(),
            "p_of_parent_population": p_uncond[cl].to_numpy(),
            "p_movie_mean": p_mov_mean[cl].reindex(gd.index).to_numpy(),
            "p_movie_median": p_mov_med[cl].reindex(gd.index).to_numpy(),
            "p_movie_q25": p_mov_q25[cl].reindex(gd.index).to_numpy(),
            "p_movie_q75": p_mov_q75[cl].reindex(gd.index).to_numpy(),
            "n_movies": n_mov.reindex(gd.index).to_numpy(),
            "n_movies_with_cluster": n_mov_with[cl].reindex(gd.index).to_numpy(),
        })
        if p_well_mean is not None:
            d["p_well_mean"] = p_well_mean[cl].reindex(gd.index).to_numpy()
            d["p_well_sd"] = p_well_sd[cl].reindex(gd.index).to_numpy()
            d["p_well_min"] = p_well_min[cl].reindex(gd.index).to_numpy()
            d["p_well_max"] = p_well_max[cl].reindex(gd.index).to_numpy()
            d["n_wells"] = n_wells.reindex(gd.index).to_numpy()
        d.insert(0, "cluster", cl)
        d.insert(0, "grouping", by)
        d.insert(0, "analysis", mc.analysis)
        d.insert(0, "model_id", mc.model_id)
        out.append(d)
    R = pd.concat(out, ignore_index=True)
    R["is_noise_category"] = R.cluster == NOISE
    return R


# ================================================================= contrasts
def _side(mc: ModelCounts, ds: Dataset, movie_ids) -> dict:
    """All per-cluster statistics for one side of a contrast."""
    mv = ds.movies
    ids = [m for m in movie_ids if m in mc.C.index]
    C = mc.C.loc[ids]
    tot = mc.tot.loc[ids]
    keep = tot > 0
    C, tot = C[keep], tot[keep]
    ids = list(C.index)
    n = C.sum(axis=0)
    d = float(tot.sum())
    if not ids:
        empty = pd.Series(np.nan, index=mc.C.columns)
        return dict(ids=[], C=C, tot=tot, n=n, d=0.0, pm=C, pw=C,
                    p_traj=empty, p_cond=empty, p_pop=empty, p_movie=empty,
                    p_movie_med=empty, p_movie_q25=empty, p_movie_q75=empty,
                    p_well=empty, p_well_sd=empty, p_well_min=empty,
                    p_well_max=empty, n_movies=0, n_wells=0, n_sessions=0,
                    n_traj=0, frac_movies_present=empty,
                    max_single_movie_share=empty, settings="", windows="",
                    inoculum="", days="", sessions="")
    pm = C.div(tot, axis=0)
    wells = mv.well_id.loc[ids]
    wn = C.groupby(wells).sum()
    wd = tot.groupby(wells).sum()
    pw = wn.div(wd, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        max_movie_share = (C.max(axis=0) / n.replace(0, np.nan))
    return dict(
        ids=ids, C=C, tot=tot, n=n, d=d, pm=pm, pw=pw,
        p_traj=n / d if d else n * np.nan,
        p_cond=n / float(mc.tot_assigned.loc[ids].sum() or np.nan),
        p_pop=n / float(mc.tot_population.loc[ids].sum() or np.nan),
        p_movie=pm.mean(), p_movie_med=pm.median(),
        p_movie_q25=pm.quantile(.25), p_movie_q75=pm.quantile(.75),
        p_well=pw.mean(), p_well_sd=pw.std(ddof=1),
        p_well_min=pw.min(), p_well_max=pw.max(),
        n_movies=len(ids), n_wells=int(pw.shape[0]),
        n_sessions=int(mv.session.loc[ids].nunique()),
        n_traj=int(d), frac_movies_present=(C > 0).mean(),
        max_single_movie_share=max_movie_share,
        settings="+".join(sorted(set(mv.setting.loc[ids]))),
        windows="+".join(sorted(set(mv.acq_window.loc[ids].astype(str)))),
        inoculum="+".join(sorted(set(mv.inoculum_uL.loc[ids].astype(str)))),
        days="+".join(sorted(set(mv.day.loc[ids]))),
        sessions="+".join(sorted(set(mv.session.loc[ids].astype(str)))),
    )


def _loo_range(A: dict, B: dict, clusters) -> tuple:
    """Leave-one-movie-out range of the trajectory-weighted difference.

    Detects a contrast carried by a single recording.
    """
    nA, dA = A["n"].reindex(clusters).to_numpy(float), float(A["d"])
    nB, dB = B["n"].reindex(clusters).to_numpy(float), float(B["d"])
    if dA <= 0 or dB <= 0:
        nan = np.full(len(clusters), np.nan)
        return nan, nan
    pA, pB = nA / dA, nB / dB

    def _loo(S, n, d):
        Cv = S["C"].reindex(columns=clusters, fill_value=0).to_numpy(float)
        tv = S["tot"].to_numpy(float)
        den = d - tv[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, (n[None, :] - Cv) / den, np.nan)

    blocks = [_loo(A, nA, dA) - pB[None, :],      # drop one movie from A
              pA[None, :] - _loo(B, nB, dB)]      # drop one movie from B
    allo = np.vstack([b for b in blocks if b.size])
    if not allo.size:
        nan = np.full(len(clusters), np.nan)
        return nan, nan
    ok = np.isfinite(allo).any(axis=0)
    lo = np.full(len(clusters), np.nan)
    hi = np.full(len(clusters), np.nan)
    if ok.any():
        lo[ok] = np.nanmin(allo[:, ok], axis=0)
        hi[ok] = np.nanmax(allo[:, ok], axis=0)
    return lo, hi


def contrast_table(mc: ModelCounts, ds: Dataset, movies_A, movies_B,
                   name: str, extra: dict | None = None) -> pd.DataFrame:
    """Per-cluster signed enrichment of condition A over condition B.

    Absolute effects are reported alongside every normalised ratio. Where a
    normalising variability is zero or undefined the normalised metric is
    flagged, never given an arbitrary denominator.
    """
    base = {"model_id": mc.model_id, "analysis": mc.analysis,
            "contrast": name, **(extra or {})}
    A = _side(mc, ds, movies_A)
    B = _side(mc, ds, movies_B)
    cl = [c for c in mc.clusters]
    meta_cols = {
        "n_traj_A": A["n_traj"], "n_traj_B": B["n_traj"],
        "n_movies_A": A["n_movies"], "n_movies_B": B["n_movies"],
        "n_wells_A": A["n_wells"], "n_wells_B": B["n_wells"],
        "n_sessions_A": A["n_sessions"], "n_sessions_B": B["n_sessions"],
        "settings_A": A["settings"], "settings_B": B["settings"],
        "windows_A": A["windows"], "windows_B": B["windows"],
        "inoculum_A": A["inoculum"], "inoculum_B": B["inoculum"],
        "days_A": A["days"], "days_B": B["days"],
        "sessions_A": A["sessions"], "sessions_B": B["sessions"],
    }
    shared_set = sorted(set(A["settings"].split("+")) & set(B["settings"].split("+")))
    meta_cols["shared_settings"] = "+".join(s for s in shared_set if s)
    meta_cols["fully_confounded_with_setting"] = bool(
        A["n_movies"] and B["n_movies"] and not meta_cols["shared_settings"])
    meta_cols["same_session_both_sides"] = bool(
        A["sessions"] == B["sessions"] and A["n_movies"] and B["n_movies"])
    meta_cols["group_support_ok"] = bool(
        A["n_movies"] >= SUPPORT["min_group_movies"]
        and B["n_movies"] >= SUPPORT["min_group_movies"]
        and A["n_traj"] >= SUPPORT["min_group_traj"]
        and B["n_traj"] >= SUPPORT["min_group_traj"])

    if not A["n_movies"] or not B["n_movies"]:
        # the comparison does not exist in this population: report it as
        # unavailable, never as a zero difference
        D = pd.DataFrame({"cluster": cl})
        for k, v in {**base, **meta_cols}.items():
            D[k] = v
        D["comparison_available"] = False
        return D

    def g(s, key):
        return s[key].reindex(cl).to_numpy(float)

    pA, pB = g(A, "p_traj"), g(B, "p_traj")
    mA, mB = g(A, "p_movie"), g(B, "p_movie")
    wA, wB = g(A, "p_well"), g(B, "p_well")
    sdA, sdB = g(A, "p_well_sd"), g(B, "p_well_sd")
    nA, nB = g(A, "n"), g(B, "n")

    nw_A, nw_B = A["n_wells"], B["n_wells"]
    pooled_sd = np.sqrt(np.where(
        (nw_A + nw_B - 2) > 0,
        (np.nan_to_num((nw_A - 1) * sdA ** 2) + np.nan_to_num((nw_B - 1) * sdB ** 2))
        / max(nw_A + nw_B - 2, 1), np.nan))
    pooled_sd = np.where((nw_A < 2) & (nw_B < 2), np.nan, pooled_sd)

    K = len(cl)
    hA = (nA + HALDANE_PSEUDOCOUNT) / (A["d"] + HALDANE_PSEUDOCOUNT * K)
    hB = (nB + HALDANE_PSEUDOCOUNT) / (B["d"] + HALDANE_PSEUDOCOUNT * K)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(pB > 0, pA / pB, np.nan)
        log2r = np.where((pA > 0) & (pB > 0), np.log2(np.where(pB > 0, pA / pB, np.nan)),
                         np.nan)
        log2r_h = np.log2(hA / hB)
        diff_over_sd = np.where(np.isfinite(pooled_sd) & (pooled_sd > 0),
                                (wA - wB) / pooled_sd, np.nan)

    # well-pair direction agreement and complete separation
    pwA, pwB = A["pw"].reindex(columns=cl), B["pw"].reindex(columns=cl)
    frac_dir, complete_sep = [], []
    for c in cl:
        a = pwA[c].dropna().to_numpy()
        b = pwB[c].dropna().to_numpy()
        if a.size == 0 or b.size == 0:
            frac_dir.append(np.nan)
            complete_sep.append(False)
            continue
        dmat = a[:, None] - b[None, :]
        s = np.sign(wA[cl.index(c)] - wB[cl.index(c)])
        frac_dir.append(float(np.mean(np.sign(dmat) == s)) if s != 0 else np.nan)
        complete_sep.append(bool(a.min() > b.max() or a.max() < b.min()))

    lo, hi = _loo_range(A, B, cl)
    dtraj = pA - pB
    sign_stable = np.where(np.isfinite(lo) & np.isfinite(hi),
                           np.sign(lo) == np.sign(hi), False) & (dtraj != 0)

    D = pd.DataFrame({
        "cluster": cl,
        "is_noise_category": [c == NOISE for c in cl],
        "comparison_available": True,
        # --- absolute enrichment
        "p_A_trajectory": pA, "p_B_trajectory": pB,
        "diff_trajectory_pp": (pA - pB) * 100,
        "p_A_movie_mean": mA, "p_B_movie_mean": mB,
        "diff_movie_pp": (mA - mB) * 100,
        "p_A_well_mean": wA, "p_B_well_mean": wB,
        "diff_well_pp": (wA - wB) * 100,
        "abs_diff_well_pp": np.abs(wA - wB) * 100,
        "p_A_conditional": g(A, "p_cond"), "p_B_conditional": g(B, "p_cond"),
        "p_A_of_parent_population": g(A, "p_pop"),
        "p_B_of_parent_population": g(B, "p_pop"),
        "diff_of_parent_population_pp": (g(A, "p_pop") - g(B, "p_pop")) * 100,
        # --- relative enrichment (unsmoothed counts retained)
        "n_A": nA.astype(int), "n_B": nB.astype(int),
        "denominator_A": A["d"], "denominator_B": B["d"],
        "prevalence_ratio": ratio,
        "log2_prevalence_ratio": log2r,
        "log2_prevalence_ratio_haldane": log2r_h,
        "zero_prevalence_A": nA == 0, "zero_prevalence_B": nB == 0,
        # --- well-level consistency
        "p_well_sd_A": sdA, "p_well_sd_B": sdB,
        "pooled_within_condition_well_sd": pooled_sd,
        "diff_well_over_within_sd": diff_over_sd,
        "within_sd_undefined": ~np.isfinite(pooled_sd),
        "p_well_min_A": g(A, "p_well_min"), "p_well_max_A": g(A, "p_well_max"),
        "p_well_min_B": g(B, "p_well_min"), "p_well_max_B": g(B, "p_well_max"),
        "frac_well_pairs_same_direction": frac_dir,
        "complete_well_separation": complete_sep,
        # --- movie-level consistency
        "p_movie_median_A": g(A, "p_movie_med"), "p_movie_median_B": g(B, "p_movie_med"),
        "p_movie_iqr_A": g(A, "p_movie_q75") - g(A, "p_movie_q25"),
        "p_movie_iqr_B": g(B, "p_movie_q75") - g(B, "p_movie_q25"),
        "frac_movies_present_A": g(A, "frac_movies_present"),
        "frac_movies_present_B": g(B, "frac_movies_present"),
        "max_single_movie_share_A": g(A, "max_single_movie_share"),
        "max_single_movie_share_B": g(B, "max_single_movie_share"),
        "loo_diff_min_pp": lo * 100, "loo_diff_max_pp": hi * 100,
        "loo_sign_stable": sign_stable,
        "driven_by_one_movie": ~sign_stable & (np.abs(dtraj) > 0),
    })
    for k, v in {**base, **meta_cols}.items():
        D[k] = v
    D["cluster_support_ok"] = (
        ((nA + nB) >= SUPPORT["min_traj_cluster"])
        & ((nA >= SUPPORT["min_traj_per_group"]) | (nB >= SUPPORT["min_traj_per_group"])))
    return D


# ============================================ day reproducibility (request B4)
def day_reproducibility(dA_tab: pd.DataFrame, dB_tab: pd.DataFrame,
                        contrast: str, model_id: str, analysis: str,
                        min_norm: float) -> pd.DataFrame:
    """Compare the signed contrast vectors obtained on the two days."""
    a = dA_tab.set_index("cluster")
    b = dB_tab.set_index("cluster")
    cl = [c for c in a.index if c in b.index]
    if not cl or not a.comparison_available.all() or not b.comparison_available.all():
        return pd.DataFrame()
    d1 = a.loc[cl, "diff_well_pp"].to_numpy(float)
    d2 = b.loc[cl, "diff_well_pp"].to_numpy(float)
    t1 = a.loc[cl, "diff_trajectory_pp"].to_numpy(float)
    t2 = b.loc[cl, "diff_trajectory_pp"].to_numpy(float)
    # fall back to the trajectory-weighted contrast where a day has one well
    use1 = np.where(np.isfinite(d1), d1, t1)
    use2 = np.where(np.isfinite(d2), d2, t2)

    n1, n2 = np.linalg.norm(use1), np.linalg.norm(use2)
    cos = (float(np.dot(use1, use2) / (n1 * n2))
           if n1 > 0 and n2 > 0 else np.nan)
    unreliable = bool(min(n1, n2) < min_norm * 100)

    agree = np.sign(use1) == np.sign(use2)
    out = pd.DataFrame({
        "model_id": model_id, "analysis": analysis, "contrast": contrast,
        "cluster": cl,
        "delta_D1_pp": use1, "delta_D2_pp": use2,
        "direction_agrees": agree & (use1 != 0) & (use2 != 0),
        "min_abs_delta_pp": np.minimum(np.abs(use1), np.abs(use2)),
        "mean_signed_delta_pp": (use1 + use2) / 2,
        "abs_magnitude_difference_pp": np.abs(np.abs(use1) - np.abs(use2)),
        "delta_D1_trajectory_pp": t1, "delta_D2_trajectory_pp": t2,
        "n_wells_A_D1": a.loc[cl, "n_wells_A"].to_numpy(),
        "n_wells_B_D1": a.loc[cl, "n_wells_B"].to_numpy(),
        "n_wells_A_D2": b.loc[cl, "n_wells_A"].to_numpy(),
        "n_wells_B_D2": b.loc[cl, "n_wells_B"].to_numpy(),
        "n_movies_A_D1": a.loc[cl, "n_movies_A"].to_numpy(),
        "n_movies_B_D1": a.loc[cl, "n_movies_B"].to_numpy(),
        "n_movies_A_D2": b.loc[cl, "n_movies_A"].to_numpy(),
        "n_movies_B_D2": b.loc[cl, "n_movies_B"].to_numpy(),
        "settings_D1": a.loc[cl, "shared_settings"].to_numpy(),
        "settings_D2": b.loc[cl, "shared_settings"].to_numpy(),
        "support_ok_D1": a.loc[cl, "group_support_ok"].to_numpy(),
        "support_ok_D2": b.loc[cl, "group_support_ok"].to_numpy(),
        "well_consistent_D1": a.loc[cl, "frac_well_pairs_same_direction"].to_numpy(),
        "well_consistent_D2": b.loc[cl, "frac_well_pairs_same_direction"].to_numpy(),
        # vector-level, identical for every row of the model/contrast
        "contrast_vector_cosine": cos,
        "contrast_vector_norm_D1": n1, "contrast_vector_norm_D2": n2,
        "contrast_vector_norm_difference": abs(n1 - n2),
        "contrast_vector_euclidean_distance": float(np.linalg.norm(use1 - use2)),
        "cosine_unreliable_near_zero_vectors": unreliable,
    })
    out["acquisition_matched_both_days"] = (
        out.settings_D1.astype(bool) & out.settings_D2.astype(bool)
        & (out.settings_D1 == out.settings_D2))
    return out
