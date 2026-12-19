"""Focused full-dataset extraction of the primary fingerprints plus the
inexpensive supplementary temporal descriptors.

Only what the agreed manifest needs is computed.  Every descriptor keeps the
mathematical definition verified in the pilot; the kernels live in
:mod:`vfpfull.kernels` and are called unchanged.  The implementation is
verified against the saved pilot feature tables before the full run
(``run/f1b_verify.py``).

Conventions preserved from the pilot
------------------------------------
* positions in um, time in s, D in um^2/s;
* ``duration_s = (end_frame - start_frame) * frame_interval_s``;
* segment ``start_idx``/``end_idx`` are 1-based inclusive indices into the
  detected points, and adjacent segments share their boundary point;
* a lag-k displacement uses only pairs whose frame difference is exactly k;
  gaps may be spanned, coordinates never interpolated;
* undefined quantities stay NaN.  Genuine zero counts stay 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

from .config import EARLY_WINDOW_S, MIN_PAIRS, STATE_ABBR, STATE_COL, STATES
from .kernels import (alpha_fit, alpha_nonnegative_fit, apparent_d, divide,
                      entropy, exact_lag_interpolated_msd, finite, five_lag_D,
                      lag_vectors, msd_table, normalized_change, num,
                      validate_inputs, weighted_mean)

TRANSITIONS = [(a, b) for a in STATES for b in STATES if a != b]


# --------------------------------------------------------------- F1 block
def f1_primary(fr, xy, dt, T):
    """The six primary F1 descriptors, plus the QC they depend on."""
    n = len(fr)
    f, q = {}, {}
    q["n_spots"] = n
    q["duration_s"] = T
    q["frame_interval_s"] = dt
    q["gap_fraction"] = 1 - n / (fr[-1] - fr[0] + 1)

    delta = np.diff(xy, axis=0)
    gap = np.diff(fr)
    lengths = np.linalg.norm(delta, axis=1)
    adj = gap == 1
    steps = lengths[adj]
    q["n_lag1_pairs"] = int(adj.sum())

    # --- mobility at a fixed physical lag -------------------------------
    msd, maxk, _ = msd_table(fr, xy, dt, T)
    af, _fit = alpha_fit(msd, maxk)
    q.update({k: af[k] for k in ("msd_logfit_r2", "n_fit_lags", "fit_max_lag_s")})
    q["alpha_raw"] = af["alpha"]

    imsd100 = exact_lag_interpolated_msd(fr, xy, dt, 0.10)
    f["D_effective_100ms"] = imsd100 / (4 * 0.10) if np.isfinite(imsd100) else np.nan
    q["interpolated_msd_100ms_um2"] = imsd100

    # --- constrained anomalous exponent ---------------------------------
    f["alpha_nonnegative"] = alpha_nonnegative_fit(msd, af["alpha"], T)

    # --- geometry --------------------------------------------------------
    centered = xy - xy.mean(axis=0)
    eig, _vec = np.linalg.eigh(centered.T @ centered / n)
    eig = np.maximum(eig, 0)
    f["radius_gyration_um"] = np.sqrt(eig.sum())
    f["asymmetry_wagner"] = (-np.log(1 - divide((eig[1] - eig[0]) ** 2, 2 * eig.sum() ** 2))
                             if eig.sum() > 0 else np.nan)

    # --- directional persistence (normalised vector autocorrelation) -----
    ok = adj[:-1] & adj[1:]
    a, b = delta[:-1][ok], delta[1:][ok]
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    f["displacement_autocorr_normalized"] = (
        float(np.clip(np.sum(a * b) / den, -1, 1)) if len(a) >= MIN_PAIRS and den > 0 else np.nan)
    q["n_autocorr_pairs"] = len(a)
    q["n_valid_triplets"] = int(ok.sum())

    # --- complexity (finite-sample fractal index) ------------------------
    L = lengths.sum()
    try:
        hull = ConvexHull(xy)
        vertices = xy[hull.vertices]
    except QhullError:
        vertices = xy
    diameter = pdist(vertices).max() if len(vertices) > 1 else 0.0
    den2 = np.log(n - 1) + np.log(diameter / L) if L > 0 and diameter > 0 else np.nan
    f["trajectory_complexity_index"] = divide(np.log(n - 1), den2) if den2 > 0 else np.nan
    q["max_pairwise_distance_um"] = diameter
    q["path_observed_um"] = L
    q["net_displacement_um"] = float(np.linalg.norm(xy[-1] - xy[0]))
    return f, q


# --------------------------------------------------------------- F2 block
def f2_primary(sg, fr, xy, dt, T):
    """The seven primary F2 descriptors."""
    f, q = {}, {}
    sg = sg.copy()
    sg["time_weight"] = (sg.end_frame - sg.start_frame) * dt
    labels = sg[STATE_COL]

    for s in STATES:
        f[f"time_frac_{s}"] = divide(sg.loc[labels == s, "time_weight"].sum(), T)
    p = np.array([f[f"time_frac_{s}"] for s in STATES], dtype=float)
    f["occupancy_entropy"] = entropy(p) / np.log(4)
    q["sum_time_occupancy"] = float(np.nansum(p))
    q["occupancy_sum_ok"] = bool(np.isclose(np.nansum(p), 1))

    # gap-aware, unit-corrected segment D, time weighted
    gap_aware, dur = [], []
    for s in sg.itertuples():
        a, b = int(s.start_idx) - 1, int(s.end_idx)
        ff, xx = fr[a:b], xy[a:b]
        gap_aware.append(five_lag_D(ff, xx, False) / dt)
        dur.append((ff[-1] - ff[0]) * dt)
    gap_aware = np.asarray(gap_aware, dtype=float)
    dur = np.asarray(dur, dtype=float)
    f["global_D_dcmss_gap_aware_time_weighted_mean"] = weighted_mean(gap_aware, dur)
    q["n_segments"] = len(sg)
    q["n_segments_D_gap_aware_valid"] = int(np.isfinite(gap_aware).sum())
    good = np.isfinite(gap_aware) & (dur > 0)
    q["D_gap_aware_time_coverage"] = divide(dur[good].sum(), dur.sum())

    v = finite(sg["mss_slope"]) if "mss_slope" in sg else np.array([])
    f["global_mss_slope_median"] = np.median(v) if len(v) else np.nan
    q["n_segments_mss_valid"] = len(v)
    return f, q, gap_aware, dur


# --------------------------------------------------------------- F3 block
def merged_runs(sg, fr, dt):
    """Merge adjacent segments sharing a state label; one row per run."""
    s = sg.copy()
    s["run_id"] = s[STATE_COL].ne(s[STATE_COL].shift()).cumsum()
    runs = (s.groupby("run_id", sort=False)
             .agg(state=(STATE_COL, "first"),
                  start_frame=("start_frame", "first"),
                  end_frame=("end_frame", "last"))
             .reset_index(drop=True))
    runs["start_s"] = (runs.start_frame - fr[0]) * dt
    runs["end_s"] = (runs.end_frame - fr[0]) * dt
    runs["duration_s"] = runs.end_s - runs.start_s
    return runs


def f3_primary(runs, fr, xy, dt, T):
    """The five primary F3 descriptors."""
    f, q = {}, {}
    st = runs.state.to_list()
    d = runs.duration_s.to_numpy()
    f["switching_rate_per_s"] = divide(len(st) - 1, T)
    f["longest_run_fraction"] = divide(d.max(), T)
    f["first_state"] = st[0]
    f["final_state"] = st[-1]

    # half-window normalised mobility change (the pilot 'half' tag)
    t = (fr - fr[0]) * dt
    W = T / 2
    half = {}
    for side, start, end in [("early", 0, W), ("late", T - W, T)]:
        m = (t >= start - 1e-10) & (t <= end + 1e-10)
        D, npair = apparent_d(fr[m], xy[m], dt) if T >= W - 1e-10 and m.sum() >= 2 else (np.nan, 0)
        half[side] = D
        q[f"half_{side}_n_pairs"] = npair
    f["half_mobility_change_normalized"] = (
        normalized_change(half["early"], half["late"]) if T >= 2 * W - 1e-10 else np.nan)
    q["half_early_D_app"] = half["early"]
    q["half_late_D_app"] = half["late"]
    return f, q


# ------------------------------------------------- supplementary temporal
def supplementary_temporal(runs, sg, fr, xy, dt, T, gap_aware, seg_dur):
    """Inexpensive sequence-derived descriptors for interpretation and the
    separate multi-state analysis.

    Missing/undefined is distinguished from a genuine zero throughout:
    counts are 0 when the event could have occurred and did not; conditional
    probabilities are NaN when their denominator is zero; event times are NaN
    with an explicit ``*_observed`` flag when the event never occurred.
    """
    f, q = {}, {}
    st = runs.state.to_list()
    d = runs.duration_s.to_numpy()
    t = (fr - fr[0]) * dt
    n_tr = len(st) - 1

    f["n_distinct_states"] = int(runs.state.nunique())
    f["n_state_runs"] = len(st)
    f["n_transitions"] = n_tr
    f["is_multistate"] = int(runs.state.nunique() > 1)
    f["first_state_duration_s"] = d[0]
    f["last_state_duration_s"] = d[-1]
    q["first_run_left_censored"] = True      # always: observation starts mid-history
    q["last_run_right_censored"] = True
    f["occupied_state_set"] = "+".join(s for s in STATES if s in set(st))
    f["first_final_state"] = f"{st[0]}->{st[-1]}"
    f["state_sequence"] = ">".join(STATE_ABBR[s] for s in st)
    f["state_sequence_len"] = len(st)

    # --- directed transitions -------------------------------------------
    counts = {k: 0 for k in TRANSITIONS}
    for a, b in zip(st[:-1], st[1:]):
        counts[(a, b)] += 1
    out_total = {a: sum(c for (x, _y), c in counts.items() if x == a) for a in STATES}
    present = set(st)
    for (a, b), v in counts.items():
        f[f"transition_{a}_to_{b}_count"] = v
        f[f"transition_{a}_to_{b}_per_s"] = divide(v, T)
        # conditional probability is undefined when the source never leaves
        f[f"transition_{a}_to_{b}_conditional"] = (
            v / out_total[a] if out_total[a] > 0 else np.nan)
        q[f"transition_from_{a}_possible"] = a in present

    f["transition_entropy"] = (entropy(np.array(list(counts.values())) / n_tr)
                               if n_tr > 0 else np.nan)
    f["n_toward_immobile"] = sum(c for (_a, b), c in counts.items() if b == "immobile")
    f["n_away_immobile"] = sum(c for (a, _b), c in counts.items() if a == "immobile")
    f["n_immediate_reversals"] = sum(a == c for a, b, c in zip(st[:-2], st[1:-1], st[2:]))
    for key in ("n_toward_immobile", "n_away_immobile", "n_immediate_reversals"):
        f[key.replace("n_", "rate_") + "_per_s"] = divide(f[key], T)

    # --- dwell times per state ------------------------------------------
    for s in STATES:
        rr = runs[runs.state == s]
        v = rr.duration_s.to_numpy()
        f[f"{s}_n_runs"] = len(v)
        f[f"{s}_dwell_total_s"] = v.sum() if len(v) else 0.0
        f[f"{s}_dwell_median_s"] = np.median(v) if len(v) else np.nan
        f[f"{s}_dwell_mean_s"] = v.mean() if len(v) else np.nan
        f[f"{s}_dwell_max_s"] = v.max() if len(v) else np.nan
        # an interior run is uncensored at both ends
        interior = rr.index.difference([0, len(runs) - 1])
        f[f"{s}_dwell_median_uncensored_s"] = (
            np.median(runs.loc[interior, "duration_s"]) if len(interior) else np.nan)
        q[f"{s}_n_uncensored_runs"] = len(interior)

    f["dwell_mean_s"] = d.mean()
    f["dwell_median_s"] = np.median(d)
    f["dwell_max_s"] = d.max()
    f["dwell_sd_s"] = np.std(d, ddof=1) if len(d) > 1 else np.nan

    # --- event times ------------------------------------------------------
    f["time_to_first_transition_s"] = d[0] if n_tr > 0 else np.nan
    q["first_transition_observed"] = n_tr > 0
    q["followup_s"] = T
    rr = runs[runs.state == "immobile"]
    f["time_to_first_immobile_s"] = rr.start_s.iloc[0] if len(rr) else np.nan
    q["first_immobile_observed"] = bool(len(rr))
    f["starts_immobile"] = int(st[0] == "immobile")

    # --- early / late halves, duration allocated across the boundary ------
    W = T / 2
    for key, start, end in [("early", 0.0, W), ("late", W, T)]:
        overlap = np.maximum(0, np.minimum(runs.end_s, end) - np.maximum(runs.start_s, start))
        for s in STATES:
            f[f"{key}_half_frac_{s}"] = divide(overlap[runs.state == s].sum(), W)
    for s in STATES:
        f[f"half_change_frac_{s}"] = f[f"late_half_frac_{s}"] - f[f"early_half_frac_{s}"]

    # --- optional coordinate-based early/late mobility change (C100) ------
    # Not a default clustering feature; reliability not established.
    c = {}
    for side, start, end in [("early", 0.0, W), ("late", W, T)]:
        m = (t >= start - 1e-10) & (t <= end + 1e-10)
        v = (exact_lag_interpolated_msd(fr[m], xy[m], dt, 0.10)
             if m.sum() >= 2 else np.nan)
        c[side] = v / (4 * 0.10) if np.isfinite(v) else np.nan
        q[f"C100_{side}_available"] = bool(np.isfinite(c[side]))
    f["D100_early"] = c["early"]
    f["D100_late"] = c["late"]
    f["C100"] = normalized_change(c["early"], c["late"])

    # --- state-resolved gap-aware mobility (for interpretation only) -------
    lab = sg[STATE_COL].to_numpy()
    for s in STATES:
        m = lab == s
        if m.any() and np.isfinite(gap_aware[m]).any():
            f[f"{s}_D_gap_aware_time_weighted"] = weighted_mean(gap_aware[m], seg_dur[m])
        else:
            f[f"{s}_D_gap_aware_time_weighted"] = np.nan
    return f, q


# ------------------------------------------------------------ per-track
def extract_track(tr, sp, sg):
    """Full primary + supplementary extraction for one trajectory."""
    sp, sg, fr, xy, dt = validate_inputs(tr, sp, sg)
    T = (fr[-1] - fr[0]) * dt
    f1, q1 = f1_primary(fr, xy, dt, T)
    f2, q2, gap_aware, seg_dur = f2_primary(sg, fr, xy, dt, T)
    runs = merged_runs(sg, fr, dt)
    f3, q3 = f3_primary(runs, fr, xy, dt, T)
    sup, q4 = supplementary_temporal(runs, sg, fr, xy, dt, T, gap_aware, seg_dur)
    qc = {**q1, **q2, **q3, **q4}
    return f1, f2, f3, sup, qc


# --------------------------------------------------------------- per-movie
#: metadata carried through from the cleaned track table
META_COLS = ["movie_id", "well_id", "experiment", "cell_line", "replicate",
             "variant", "virus", "virus_state", "acq_window", "inoculum_uL",
             "frame_interval_s", "in_land_analysis", "n_spots", "duration_s",
             "start_frame", "end_frame", "mean_x", "mean_y", "dominant_state",
             "gap_fraction", "n_gap_events", "max_consec_missing",
             "max_local_gap_density", "median_local_gap_density",
             "bad_window_fraction", "n_valid_pairs", "n_valid_triplets",
             "n_segments_all", "core_comparison"]

#: per-track localisation-quality summaries aggregated from the spot table
SPOT_QUALITY = ["quality", "snr_ch1", "contrast_ch1", "radius",
                "total_intensity_ch1", "std_intensity_ch1"]


def extract_movie(movie_id, tracks, segments, spots):
    """Extract every trajectory of one movie.  Returns five frames + errors."""
    rows_f1, rows_f2, rows_f3, rows_sup, rows_qc, errors = [], [], [], [], [], []
    sp_by = {k: v for k, v in spots.groupby("track_id", sort=False)}
    sg_by = {k: v for k, v in segments.groupby("track_id", sort=False)}

    for tr in tracks.to_dict("records"):
        tid = tr["track_id"]
        try:
            sp, sg = sp_by.get(tid), sg_by.get(tid)
            if sp is None or sg is None:
                raise ValueError("missing spot or segment rows")
            f1, f2, f3, sup, qc = extract_track(tr, sp, sg)
        except Exception as exc:                       # logged, never silent
            errors.append({"track_id": tid, "movie_id": movie_id,
                           "error": type(exc).__name__, "message": str(exc)[:300]})
            continue
        for tgt, d in ((rows_f1, f1), (rows_f2, f2), (rows_f3, f3),
                       (rows_sup, sup), (rows_qc, qc)):
            tgt.append({"track_id": tid, **d})

    def frame(rows):
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).set_index("track_id")

    # localisation-quality medians, computed once per movie
    cols = [c for c in SPOT_QUALITY if c in spots.columns]
    qual = (spots.groupby("track_id")[cols].median()
            .rename(columns={c: f"spot_{c}_median" for c in cols})) if cols else pd.DataFrame()

    QC = frame(rows_qc)
    if len(QC) and len(qual):
        QC = QC.join(qual, how="left")
    return frame(rows_f1), frame(rows_f2), frame(rows_f3), frame(rows_sup), QC, \
        pd.DataFrame(errors)
