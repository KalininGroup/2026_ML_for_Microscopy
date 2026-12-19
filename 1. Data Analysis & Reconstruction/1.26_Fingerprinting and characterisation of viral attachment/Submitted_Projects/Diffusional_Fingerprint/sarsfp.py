"""
Trajectory fingerprinting for the SARS-CoV-2 surface-dynamics hackathon dataset.

Design decisions (see README.md of the dataset, "Caveats"):

* `class_final` is the default state label; `class_dcmss` is available for robustness checks.
* Consecutive segments of the same state are merged into *runs* before any dwell time
  or transition is computed (the reclassification creates same-state neighbours).
* Adjacent segments share their boundary point, so a run of `n_points` points spans
  `n_points - 1` frame intervals. Occupancies are weighted by intervals, not points.
* Dwell times are censored at the track ends: only *interior* runs (neither first nor
  last of a track) enter dwell-time statistics.
* Every movie has its own frame interval; all times come from `duration_s` /
  `start_time_s`, which are already in seconds, never from frame counts.
* The well is the unit of replication. Tracks inside a well are not independent, so
  condition-level statistics are computed over wells.

Typical use
-----------
    import sarsfp
    d = sarsfp.load(sarsfp.LOCAL)            # tracks, segments, metadata
    runs = sarsfp.make_runs(d.segments)
    tfp  = sarsfp.track_fingerprints(runs, d.tracks, d.segments)
    wfp  = sarsfp.well_fingerprints(tfp, runs)
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import pandas as pd

STATES = ["immobile", "confined", "free", "directed"]
# `unclassified` (segments too short for DC-MSS) is kept as a label so that the
# segments of a track tile it completely; it is excluded from every descriptor.
OTHER = "unclassified"
STATES_ALL = STATES + [OTHER]
STATE_COLORS = {"immobile": "#1f77b4", "confined": "#2ca02c",
                "free": "#ff7f0e", "directed": "#d62728", "unclassified": "#9e9e9e"}

HERE = Path(__file__).resolve().parent
# Dataset root. Set SARS2_ROOT to the folder holding tables/ and metadata/ to run
# against the dataset itself; otherwise the local copy under data/ is used.
LOCAL = Path(os.environ.get("SARS2_ROOT", HERE / "data"))
DRIVE = Path(os.environ.get(
    "SARS2_ROOT",
    "/media/hache/Elements/hackathon_work/SARS2_surface_dynamics_hackathon"))

LABEL_COLS = ["movie_id", "well_id", "experiment", "cell_line", "replicate",
              "variant", "virus", "virus_state", "acq_window", "frame_interval_s",
              "core_comparison", "inoculum_uL"]


@dataclass
class Data:
    tracks: pd.DataFrame
    segments: pd.DataFrame
    wells: pd.DataFrame
    movies: pd.DataFrame
    root: Path


def load(root=LOCAL, analysis="All", qc_only=True, state_col="class_final") -> Data:
    """Load tracks + segments. `root` may be the local copy or the dataset folder."""
    root = Path(root)
    tdir = root if (root / "tracks_all.parquet").exists() else root / "tables"
    mdir = root / "metadata"
    tracks = pd.read_parquet(tdir / "tracks_all.parquet")
    segs = pd.read_parquet(tdir / "segments_all.parquet")
    if analysis is not None:
        segs = segs[segs["analysis"] == analysis]
    if qc_only:
        tracks = tracks[tracks["qc_pass"]]
        segs = segs[segs["qc_pass"]]
    segs = segs.copy()
    segs["state"] = segs[state_col].where(segs[state_col].isin(STATES), OTHER)
    return Data(tracks.reset_index(drop=True), segs.reset_index(drop=True),
                pd.read_csv(mdir / "wells.csv"), pd.read_csv(mdir / "movies.csv"), root)


# --------------------------------------------------------------------------- runs
def make_runs(segs: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive same-state segments of a track into runs.

    A run keeps: the experimental labels, its state, start/end point index and frame,
    start time, summed duration, point count, point-weighted D and conf_radius,
    position in the track, and flags for being the first / last run of its track.
    """
    s = segs.sort_values(["track_id", "seg_idx"]).copy()
    new = (s["state"] != s["state"].shift()) | (s["track_id"] != s["track_id"].shift())
    s["run_id"] = new.cumsum()
    s["wD"] = s["D"] * s["n_points"]
    s["wR"] = s["conf_radius"] * s["n_points"]

    g = s.groupby("run_id", sort=True)
    keep = ["track_id", "state"] + [c for c in LABEL_COLS if c in s.columns]
    out = g[keep].first()
    out["start_idx"] = g["start_idx"].min()
    out["end_idx"] = g["end_idx"].max()
    out["start_frame"] = g["start_frame"].min()
    out["end_frame"] = g["end_frame"].max()
    out["start_time_s"] = g["start_time_s"].min()
    out["duration_s"] = g["duration_s"].sum()
    out["n_points"] = out["end_idx"] - out["start_idx"] + 1
    out["n_intervals"] = out["n_points"] - 1           # shared boundary points
    npts = g["n_points"].sum()
    out["D"] = g["wD"].sum() / npts
    out["conf_radius"] = g["wR"].sum() / npts
    out["n_merged"] = g.size()
    out = out.reset_index(drop=True)

    out["run_idx"] = out.groupby("track_id").cumcount()
    n_runs = out.groupby("track_id")["run_idx"].transform("max")
    out["n_runs"] = n_runs + 1
    out["is_first"] = out["run_idx"] == 0
    out["is_last"] = out["run_idx"] == n_runs
    out["censored"] = out["is_first"] | out["is_last"]
    return out


# --------------------------------------------------------------- track fingerprint
def track_fingerprints(runs: pd.DataFrame, tracks: pd.DataFrame,
                       segs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One fingerprint row per track.

    Columns: occupancy per state (interval-weighted), D and confinement radius per
    state (point-weighted means), number of runs and switches, switch rate per second,
    first/last state, time to the first immobile run, and track-level bookkeeping.
    """
    occ_all = runs.pivot_table(index="track_id", columns="state", values="n_intervals",
                               aggfunc="sum", fill_value=0).reindex(
                                   columns=STATES_ALL, fill_value=0)
    frac_unc = (occ_all[OTHER] / occ_all.sum(axis=1).replace(0, np.nan)).rename("frac_unclassified")
    occ = occ_all[STATES]
    tot = occ.sum(axis=1).replace(0, np.nan)
    occ = occ.div(tot, axis=0).add_prefix("occ_")

    r = runs[runs["state"].isin(STATES)]
    r = r.assign(_wD=r["D"] * r["n_points"], _wR=r["conf_radius"] * r["n_points"])
    gp = r.groupby(["track_id", "state"])
    wsum = gp["n_points"].sum()
    D = (gp["_wD"].sum() / wsum).unstack("state").reindex(columns=STATES).add_prefix("D_")
    R = (gp["_wR"].sum() / wsum).unstack("state").reindex(columns=STATES).add_prefix("Rconf_")

    g = r.groupby("track_id")
    base = pd.DataFrame({
        "n_runs": g.size(),      # classified runs only
        "seg_time_s": g["duration_s"].sum(),
        "n_seg_points": g["n_points"].sum(),
        "first_state": g["state"].first(),
        "last_state": g["state"].last(),
    })
    base["n_switches"] = base["n_runs"] - 1
    base["switch_rate_s"] = base["n_switches"] / base["seg_time_s"].replace(0, np.nan)

    imm = r[r["state"] == "immobile"].groupby("track_id")["start_time_s"].min()
    t0 = r.groupby("track_id")["start_time_s"].min()
    base["t_to_immobile_s"] = (imm - t0)                      # NaN if never immobile
    base["ever_immobile"] = base.index.isin(imm.index)

    fp = pd.concat([base, frac_unc, occ, D, R], axis=1)

    tcols = ["track_id", "n_spots", "duration_s", "n_gaps", "n_segments_all",
             "in_land_analysis", "mean_x", "mean_y"] + LABEL_COLS
    tcols = [c for c in tcols if c in tracks.columns]
    fp = fp.join(tracks.set_index("track_id")[[c for c in tcols if c != "track_id"]])
    return fp.reset_index()


# ---------------------------------------------------------------- dwell / transitions
def dwell_times(runs: pd.DataFrame, interior_only=True) -> pd.DataFrame:
    """Run durations per state. Interior runs only, because the first and last run of
    every track are cut by the track boundaries (right/left censored)."""
    d = runs[runs["state"].isin(STATES)]
    d = d[~d["censored"]] if interior_only else d
    return d[["track_id", "state", "duration_s", "n_points", "D", "conf_radius"] +
             [c for c in LABEL_COLS if c in d.columns]].copy()


def transition_matrix(runs: pd.DataFrame, normalize=True) -> pd.DataFrame:
    """state -> next-state counts between consecutive runs of a track."""
    s = runs.sort_values(["track_id", "run_idx"])
    nxt = s.groupby("track_id")["state"].shift(-1)
    ok = s["state"].isin(STATES) & nxt.isin(STATES)      # skip unclassified runs
    s, nxt = s[ok], nxt[ok]
    t = pd.crosstab(s["state"], nxt).reindex(index=STATES, columns=STATES, fill_value=0)
    t.index.name, t.columns.name = "from", "to"
    if normalize:
        t = t.div(t.sum(axis=1).replace(0, np.nan), axis=0)
    return t


def transition_rates(runs: pd.DataFrame, group_cols=("well_id",)) -> pd.DataFrame:
    """Per group: one row with the 12 off-diagonal transition probabilities
    (row-normalised, diagonal is zero by construction since runs merge same states)."""
    s = runs.sort_values(["track_id", "run_idx"]).copy()
    s["to_state"] = s.groupby("track_id")["state"].shift(-1)
    s = s[s["state"].isin(STATES) & s["to_state"].isin(STATES)]
    # Groups come from `runs`, not from `s`: a group can legitimately contain no
    # transition at all (a short fixed window cuts every track inside one DC-MSS
    # segment, so nothing ever switches). Such a group gets NaN probabilities and
    # n_transitions = 0 rather than vanishing from the table.
    # Keys are normalised to tuples on both sides: pandas yields a scalar key when
    # grouping by a one-element list, which would never match a tuple from itertuples.
    def _key(k):
        return k if isinstance(k, tuple) else (k,)

    keys = runs[list(group_cols)].drop_duplicates()
    present = {_key(k): g for k, g in s.groupby(list(group_cols))} if len(s) else {}
    rows = []
    for key in (keys.itertuples(index=False, name=None)):
        g = present.get(key)
        if g is None:
            rec = dict(zip(group_cols, key))
            for a in STATES:
                for b in STATES:
                    if a != b:
                        rec[f"p_{a}_to_{b}"] = np.nan
            rec["n_transitions"] = 0
            rows.append(rec)
            continue
        t = pd.crosstab(g["state"], g["to_state"]).reindex(index=STATES, columns=STATES,
                                                           fill_value=0)
        p = t.div(t.sum(axis=1).replace(0, np.nan), axis=0)
        rec = dict(zip(group_cols, key))
        for a in STATES:
            for b in STATES:
                if a != b:
                    rec[f"p_{a}_to_{b}"] = p.loc[a, b]
        rec["n_transitions"] = int(t.values.sum())
        rows.append(rec)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- well fingerprint
def well_fingerprints(tfp: pd.DataFrame, runs: pd.DataFrame,
                      group_cols=("well_id",), min_points=0) -> pd.DataFrame:
    """Aggregate track fingerprints to the level of replication (default: the well).

    Occupancies are pooled over all intervals of the group (not a mean of per-track
    fractions, which would over-weight short tracks). D and confinement radius are
    medians over runs. Dwell times use interior runs only.
    """
    gc = list(group_cols)
    t = tfp[tfp["n_seg_points"] >= min_points] if min_points else tfp
    keep_tracks = set(t["track_id"])
    r = runs[runs["track_id"].isin(keep_tracks)]

    occ_all = r.pivot_table(index=gc, columns="state", values="n_intervals",
                            aggfunc="sum", fill_value=0).reindex(columns=STATES_ALL,
                                                                 fill_value=0)
    frac_unc = (occ_all[OTHER] / occ_all.sum(axis=1)).rename("frac_unclassified")
    occ = occ_all[STATES]
    occ = occ.div(occ.sum(axis=1), axis=0).add_prefix("occ_")
    r = r[r["state"].isin(STATES)]

    Dm = r.pivot_table(index=gc, columns="state", values="D",
                       aggfunc="median").reindex(columns=STATES).add_prefix("D_med_")
    Rm = r.pivot_table(index=gc, columns="state", values="conf_radius",
                       aggfunc="median").reindex(columns=STATES).add_prefix("Rconf_med_")

    dw = dwell_times(r)
    dwm = dw.pivot_table(index=gc, columns="state", values="duration_s",
                         aggfunc="median").reindex(columns=STATES).add_prefix("dwell_med_s_")
    dwn = dw.pivot_table(index=gc, columns="state", values="duration_s",
                         aggfunc="size").reindex(columns=STATES).add_prefix("n_interior_")

    g = t.groupby(gc)
    misc = pd.DataFrame({
        "n_tracks": g.size(),
        "n_runs_med": g["n_runs"].median(),
        "track_points_med": g["n_seg_points"].median(),
        "track_dur_med_s": g["seg_time_s"].median(),
        "switch_rate_med_s": g["switch_rate_s"].median(),
        "frac_ever_immobile": g["ever_immobile"].mean(),
        "frac_multistate": g.apply(lambda x: (x["n_runs"] > 1).mean(), include_groups=False),
        "t_to_immobile_med_s": g["t_to_immobile_s"].median(),
    })
    # switches per second of tracked time, pooled (robust to short tracks)
    pooled = g.apply(lambda x: x["n_switches"].sum() / max(x["seg_time_s"].sum(), 1e-9),
                     include_groups=False).rename("switch_rate_pooled_s")

    tr = transition_rates(r, group_cols=tuple(gc)).set_index(gc)
    out = pd.concat([misc, pooled, frac_unc, occ, Dm, Rm, dwm, dwn, tr],
                    axis=1).reset_index()

    labels = (tfp.groupby(gc)[[c for c in ["cell_line", "replicate", "variant", "virus",
                                           "virus_state", "acq_window", "experiment",
                                           "core_comparison", "well_id"]
                               if c in tfp.columns and c not in gc]].first().reset_index())
    return out.merge(labels, on=gc, how="left")


def condition_label(df: pd.DataFrame) -> pd.Series:
    v = df["variant"].str.replace(r" \(ancestral\)", "", regex=True)
    st = df["virus_state"].where(df["virus_state"].isin(["active", "inactive"]), "")
    return (df["cell_line"] + " / " + v + np.where(st != "", " " + st, "")).rename("condition")


# ------------------------------------------------------------------ length matching
def truncate_runs(runs: pd.DataFrame, window_points: int) -> pd.DataFrame:
    """Clip every track to its first `window_points` localisations.

    Track length is strongly confounded with condition in this dataset, and almost
    every descriptor depends on it (an immobile particle stays in the field of view
    and gets a long track, so long tracks look more immobile). Computing the
    fingerprint on a fixed window of equal length for every track removes that
    dependence by construction, at the price of dropping tracks shorter than the
    window.

    Only tracks with at least `window_points` segmented points are kept. Run
    durations are recomputed from the clipped interval count and the movie's own
    frame interval, so they stay in seconds.
    """
    w = int(window_points)
    r = runs.copy()
    long_enough = r.groupby("track_id")["end_idx"].transform("max") >= w
    r = r[long_enough & (r["start_idx"] < w)].copy()
    r["end_idx"] = r["end_idx"].clip(upper=w)
    r["n_points"] = r["end_idx"] - r["start_idx"] + 1
    r["n_intervals"] = r["end_idx"] - r["start_idx"]
    r["duration_s"] = r["n_intervals"] * r["frame_interval_s"]
    r["start_time_s"] = r["start_time_s"]          # unchanged: start of the run
    r = r[r["n_intervals"] > 0].copy()
    r["run_idx"] = r.groupby("track_id").cumcount()
    n = r.groupby("track_id")["run_idx"].transform("max")
    r["n_runs"] = n + 1
    r["is_first"] = r["run_idx"] == 0
    r["is_last"] = r["run_idx"] == n
    # in a fixed window the last run is cut by the window, not by the track
    r["censored"] = r["is_first"] | r["is_last"]
    r["window_points"] = w
    return r.reset_index(drop=True)


def stratified_occupancy(tfp: pd.DataFrame, group_cols=("well_id",),
                         bins=(0, 40, 80, 160, 320, 10**9),
                         weights: pd.Series | None = None) -> pd.DataFrame:
    """Occupancy per group, direct-standardised to a common track-length distribution.

    An alternative to `truncate_runs`: compute occupancy inside track-length strata,
    then re-weight the strata to one reference distribution (by default the pooled
    distribution over all tracks), so groups are compared at matched track lengths
    without discarding short tracks.
    """
    t = tfp.copy()
    t["_stratum"] = pd.cut(t["n_seg_points"], bins=list(bins))
    occ_cols = [f"occ_{s}" for s in STATES]
    cell = t.groupby(list(group_cols) + ["_stratum"], observed=True)[occ_cols].mean()
    if weights is None:
        weights = t["_stratum"].value_counts(normalize=True)
    w = weights / weights.sum()
    cell = cell.reset_index()
    cell["_w"] = cell["_stratum"].map(w).fillna(0.0)
    out = (cell.set_index(list(group_cols))
               .groupby(level=list(range(len(group_cols))))
               .apply(lambda g: pd.Series(
                   {c: np.average(g[c], weights=g["_w"]) if g["_w"].sum() > 0 else np.nan
                    for c in occ_cols}), include_groups=False))
    return out.add_suffix("_std").reset_index()
