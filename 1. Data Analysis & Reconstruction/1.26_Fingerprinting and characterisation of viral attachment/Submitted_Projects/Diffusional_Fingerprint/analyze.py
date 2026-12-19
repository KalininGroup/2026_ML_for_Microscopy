"""
Fingerprinting analysis: build the well-level fingerprint, screen descriptors for
reproducibility, and compare conditions anchored to the internal Wuhan reference.

Run:  python analyze.py            (writes out/*.csv and out/*.png)

The three design choices that drive everything here:

1. Tracks are cut to a fixed window (default 40 localisations), because track length
   is confounded with condition and every descriptor depends on it.
2. The well is the unit of replication; condition statistics are computed over wells.
3. Day (experiment) effects are large, so conditions are compared *within* an
   experiment, and across experiments only relative to the Wuhan wells, which are the
   one condition present in all three experiments.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sarsfp  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

COORD_FEATS = ["alpha", "log_msd1", "log_Rg", "straightness", "turn_meancos",
               "nongauss", "asphericity", "msd_ratio_8_1", "sigma_loc_um"]
OCC_FEATS = [f"occ_{s}" for s in sarsfp.STATES]
DWELL_FEATS = [f"dwell_med_s_{s}" for s in sarsfp.STATES]
TRANS_FEATS = ["p_immobile_to_free", "p_free_to_immobile", "p_confined_to_free",
               "p_free_to_confined"]


def _numeric(w: pd.DataFrame, feats) -> pd.DataFrame:
    """Cast the descriptor columns to plain float: pandas nullable dtypes (Int64,
    boolean) propagate pd.NA, which numpy's nan-aware reductions cannot handle."""
    w = w.copy()
    for f in feats:
        if f in w:
            w[f] = pd.to_numeric(w[f], errors="coerce").astype(float)
    return w


# --------------------------------------------------------------------------- build
def track_table(window=40, state_col="class_final", root=sarsfp.LOCAL,
                analysis="All") -> pd.DataFrame:
    """Per-track fingerprint: DC-MSS descriptors + coordinate descriptors, one window.

    `analysis="Land"` uses the DC-MSS segmentation computed on the landing subset
    (tracks that appear after the movie starts) instead of on every track. Segment
    boundaries are identical between the two, but 6.8 % of `class_final` labels
    differ because the confined->immobile reclassification threshold was recomputed
    for that subset, so the state-derived descriptors are not interchangeable.
    The coordinate descriptors from spotfp.py never touch the segmentation and are
    unaffected.
    """
    d = sarsfp.load(root, state_col=state_col, analysis=analysis)
    runs = sarsfp.make_runs(d.segments)
    tr = sarsfp.truncate_runs(runs, window)
    tfp = sarsfp.track_fingerprints(tr, d.tracks)
    sp = pd.read_parquet(HERE / "data" / f"spotfp_W{window}.parquet")
    m = tfp.merge(sp.drop(columns=["frame_interval_s", "window_points"]),
                  on="track_id", how="inner")
    with np.errstate(divide="ignore", invalid="ignore"):
        m["log_msd1"] = np.log10(m["msd1_um2"].where(m["msd1_um2"] > 0))
        m["log_Rg"] = np.log10(m["Rg_um"].where(m["Rg_um"] > 0))
    m["condition"] = sarsfp.condition_label(m)
    return m, tr


FLOOR_Q = 0.05


def noise_floor(m: pd.DataFrame, group_cols=("well_id",), q=FLOOR_Q) -> pd.DataFrame:
    """Per-well localisation-noise floor, estimated from the stillest tracks only.

    MSD at lag 1 is 4*D*dt + 4*sigma^2, so for a track that barely moves it is just
    4*sigma^2. The q-quantile of msd1 over a well therefore estimates that well's
    noise floor from its stillest tracks.

    Why not the per-track MSD intercept (`sigma_loc_um`): that route is circular
    against the immobile fraction. A track DC-MSS calls immobile has a small
    intercept by construction, so the two correlate whatever the optics did. The
    quantile here is taken over all tracks of the well without using any state
    label, which breaks that loop -- it is still not fully independent (a well of
    genuinely stuck particles has a low 5th percentile too), so it bounds the
    noise floor from above rather than measuring it.
    """
    gc = list(group_cols)
    x = pd.to_numeric(m["msd1_um2"], errors="coerce")
    f = m[gc].copy()
    f["_m"] = x.to_numpy()
    f = f[f["_m"] > 0].dropna(subset=["_m"])
    out = f.groupby(gc)["_m"].quantile(q).rename("msd1_floor_um2").reset_index()
    out["sigma_floor_um"] = np.sqrt(out["msd1_floor_um2"] / 4.0)
    out["n_tracks_floor"] = f.groupby(gc)["_m"].size().to_numpy()
    return out


def well_table(m: pd.DataFrame, tr: pd.DataFrame, group_cols=("well_id",)) -> pd.DataFrame:
    """Well-level fingerprint: pooled occupancies and transitions (from the runs),
    median coordinate descriptors (from the tracks)."""
    gc = list(group_cols)
    w = sarsfp.well_fingerprints(m, tr, group_cols=tuple(gc))
    coord = m.groupby(gc)[COORD_FEATS].median()
    coord_iqr = m.groupby(gc)[["alpha", "log_msd1"]].quantile(.75) - \
        m.groupby(gc)[["alpha", "log_msd1"]].quantile(.25)
    coord_iqr.columns = [c + "_iqr" for c in coord_iqr.columns]
    w = w.merge(coord.join(coord_iqr).reset_index(), on=gc, how="left")
    w = w.merge(noise_floor(m, tuple(gc)), on=gc, how="left")
    w["condition"] = sarsfp.condition_label(w)
    return w


# ------------------------------------------------------------------ reproducibility
def reproducibility(w: pd.DataFrame, feats) -> pd.DataFrame:
    """For every descriptor: the spread between wells of the same condition and day,
    the size of the day effect, and the size of the largest condition effect, all in
    the same units. A descriptor is only usable if the condition effect it shows is
    larger than both of the others."""
    rows = []
    w = _numeric(w, feats)
    cal = w[w["cell_line"] == "Calu-3"]
    for f in feats:
        if f not in w:
            continue
        # well-to-well spread within condition x day (the true noise level)
        g = cal.groupby(["condition", "replicate"])[f]
        within = np.sqrt(np.nanmean(g.var(ddof=1).dropna())) if len(g) else np.nan
        # day effect: same conditions, different day
        piv = cal.pivot_table(index="condition", columns="replicate", values=f, aggfunc="mean")
        day = np.nanmean(np.abs(piv["D2"] - piv["D1"])) if {"D1", "D2"} <= set(piv.columns) else np.nan
        # largest condition contrast within a day
        cond = np.nanmean([cal[cal.replicate == r].groupby("condition")[f].mean().pipe(
            lambda s: s.max() - s.min()) for r in ("D1", "D2")])
        rows.append(dict(feature=f, within_well_sd=within, day_effect=day,
                         cond_range_within_day=cond,
                         day_over_noise=day / within if within else np.nan,
                         cond_over_noise=cond / within if within else np.nan,
                         cond_over_day=cond / day if day else np.nan))
    return pd.DataFrame(rows).sort_values("cond_over_day", ascending=False)


def anchored(w: pd.DataFrame, feats) -> pd.DataFrame:
    """Each well minus the mean of the Wuhan wells of the same experiment.

    Wuhan is the only condition measured in all three experiments, so it is the
    internal reference that makes other conditions comparable across days."""
    out = []
    w = _numeric(w, feats)
    for exp, g in w.groupby("experiment"):
        ref = g[g["variant"] == "Wuhan (ancestral)"][feats].mean()
        gg = g.copy()
        for f in feats:
            gg[f] = g[f] - ref[f]
        out.append(gg)
    return pd.concat(out, ignore_index=True)


def paired_contrast(w: pd.DataFrame, feats, a, b, by=("experiment",)) -> pd.DataFrame:
    """Contrast condition a vs b computed separately inside each experiment, so no
    comparison ever crosses a day. Reports the per-day difference and whether the
    sign is the same on every day."""
    rows = []
    w = _numeric(w, feats)
    for f in feats:
        diffs, days = [], []
        for key, g in w.groupby(list(by)):
            ga, gb = g[g["condition"] == a][f], g[g["condition"] == b][f]
            if len(ga) and len(gb):
                dv = ga.mean() - gb.mean()
                if pd.notna(dv):
                    diffs.append(float(dv))
                    days.append(key if isinstance(key, str) else key[0])
        if not diffs:
            continue
        noise = np.nanmean([g.groupby("condition")[f].std(ddof=1).mean()
                            for _, g in w.groupby(list(by))])
        rows.append(dict(feature=f, n_days=len(diffs), mean_diff=np.mean(diffs),
                         per_day=", ".join(f"{d}:{v:+.3f}" for d, v in zip(days, diffs)),
                         same_sign=bool(len(set(np.sign(diffs))) == 1) if diffs else False,
                         well_noise_sd=noise,
                         diff_over_noise=abs(np.mean(diffs)) / noise if noise else np.nan))
    return pd.DataFrame(rows).sort_values("diff_over_noise", ascending=False)


# ------------------------------------------------------------------- track classes
SCALE_FREE = ["alpha", "straightness", "turn_meancos", "nongauss", "asphericity"]
WITH_SCALE = SCALE_FREE + ["log_msd1", "log_Rg"]


def fit_clusters(m: pd.DataFrame, feats=SCALE_FREE, k_range=range(2, 9), seed=0,
                 sample=20000, tol=0.02):
    """Gaussian-mixture behavioural classes on the coordinate fingerprint.

    `feats` defaults to the scale-free descriptors: clustering on quantities that
    carry the per-well mobility scale (log MSD, log Rg) mostly reproduces that scale,
    which is exactly the nuisance the day effect lives in.
    """
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    X = m[feats].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    sc = StandardScaler().fit(X[ok])
    Z = sc.transform(X[ok])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), min(sample, len(Z)), replace=False)
    bic = {}
    for k in k_range:
        g = GaussianMixture(k, covariance_type="full", random_state=seed, n_init=2).fit(Z[idx])
        bic[k] = g.bic(Z[idx])
    # BIC keeps falling with k on 66 k tracks, so take the elbow instead of the
    # minimum: the smallest k whose remaining BIC gain is under `tol` of the total.
    ks = sorted(bic)
    span = bic[ks[0]] - bic[ks[-1]]
    best = next((k for k in ks if (bic[k] - bic[ks[-1]]) <= tol * span), ks[-1])
    gm = GaussianMixture(best, covariance_type="full", random_state=seed,
                         n_init=4).fit(Z[idx])
    lab = np.full(len(m), -1)
    lab[ok] = gm.predict(Z)
    out = m[["track_id", "well_id", "experiment", "cell_line", "replicate",
             "variant", "virus_state", "condition"]].copy()
    out["cluster"] = lab
    return out, dict(bic=bic, k=best, model=gm, scaler=sc, feats=list(feats))


def cluster_composition(lab: pd.DataFrame, group_cols=("well_id",)) -> pd.DataFrame:
    gc = list(group_cols)
    t = lab[lab["cluster"] >= 0]
    comp = pd.crosstab([t[c] for c in gc], t["cluster"], normalize="index")
    comp.columns = [f"cl{c}" for c in comp.columns]
    labels = t.groupby(gc)[["cell_line", "replicate", "variant", "virus_state",
                            "experiment", "condition"]].first()
    return comp.join(labels).reset_index()


def cluster_profile(m: pd.DataFrame, lab: pd.DataFrame, feats) -> pd.DataFrame:
    """Median descriptor values per cluster, to say what each class is."""
    j = m.merge(lab[["track_id", "cluster"]], on="track_id")
    j = j[j["cluster"] >= 0]
    cols = list(dict.fromkeys(list(feats) + ["alpha", "log_msd1", "log_Rg", "straightness",
                                             "turn_meancos", "nongauss", "asphericity"]
                              + OCC_FEATS))
    p = j.groupby("cluster")[cols].median()
    p["n_tracks"] = j.groupby("cluster").size()
    p["share"] = p["n_tracks"] / p["n_tracks"].sum()
    return p
