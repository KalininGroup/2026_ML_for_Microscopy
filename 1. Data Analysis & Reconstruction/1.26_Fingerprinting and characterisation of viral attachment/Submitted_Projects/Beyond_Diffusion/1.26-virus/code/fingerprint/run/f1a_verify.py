"""Stage 1a - verify the focused extractor against the saved pilot features.

The optimised implementation is only trusted if it reproduces the previously
saved values for a representative subset of the 5,000 screening trajectories:
numerical agreement, missing-value pattern, support flags, units and track
identifiers.  Discrepancies are reported, never silently accepted.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from vfpfull.config import OUT, RELY_DIR, SCREEN_DIR, SPOTS, DATASETS, ensure_out, P, write_versions
from vfpfull.extract import extract_movie

N_MOVIES = 12
RTOL, ATOL = 1e-9, 1e-12

ensure_out()
write_versions()
LOG = OUT / "logs" / "stage1a_verify.txt"
LOG.write_text("", encoding="utf-8")


def log(m):
    print(m, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(str(m) + "\n")


# ------------------------------------------------------------- pilot tables
pF1 = pd.read_parquet(RELY_DIR / "F1_augmented.parquet")
pF2 = pd.read_parquet(RELY_DIR / "F2_augmented.parquet")
pF3 = pd.read_parquet(RELY_DIR / "F3_augmented.parquet")
pQC = pd.read_parquet(RELY_DIR / "QC_augmented.parquet")
sample_meta = pd.read_parquet(SCREEN_DIR / "sample_metadata.parquet")
log(f"pilot tables: F1 {pF1.shape}, F2 {pF2.shape}, F3 {pF3.shape}, QC {pQC.shape}")

# derived pilot columns, exactly as vfp.io.add_derived builds them
pF1 = pF1.copy()
pF1["D_effective_100ms"] = pF1["interpolated_msd_100ms_um2"] / (4 * 0.10)

tracks = pd.read_parquet(DATASETS / "tracks.parquet")
segs = pd.read_parquet(DATASETS / "segments.parquet")
segs = segs[segs["analysis"] == "All"]

# movies that contribute the most pilot trajectories, spanning frame intervals
pilot_ids = pF1.index
tsub = tracks[tracks.track_id.isin(pilot_ids)]
by_movie = (tsub.groupby("movie_id")
            .agg(n=("track_id", "size"), dt=("frame_interval_s", "first"),
                 cell=("cell_line", "first"), rep=("replicate", "first")).reset_index())
pick = (by_movie.sort_values("n", ascending=False)
        .groupby(["cell", "rep", by_movie.dt.round(4)], observed=True)
        .head(2).sort_values("n", ascending=False).head(N_MOVIES))
log(f"\nverifying on {len(pick)} movies:\n{pick.to_string(index=False)}")

# ------------------------------------------------------------- recompute
parts = {k: [] for k in ("F1", "F2", "F3", "SUP", "QC")}
errs = []
for mid in pick.movie_id:
    tk = tracks[(tracks.movie_id == mid) & (tracks.track_id.isin(pilot_ids))]
    sg = segs[segs.track_id.isin(tk.track_id)]
    sp = pd.read_parquet(SPOTS / f"{mid}.parquet")
    sp = sp[sp.track_id.isin(tk.track_id)]
    f1, f2, f3, sup, qc, er = extract_movie(mid, tk, sg, sp)
    for k, v in zip(("F1", "F2", "F3", "SUP", "QC"), (f1, f2, f3, sup, qc)):
        if len(v):
            parts[k].append(v)
    if len(er):
        errs.append(er)

new = {k: (pd.concat(v) if v else pd.DataFrame()) for k, v in parts.items()}
ERR = pd.concat(errs, ignore_index=True) if errs else pd.DataFrame()
log(f"\nrecomputed {len(new['F1'])} trajectories, {len(ERR)} extraction errors")
if len(ERR):
    log(ERR.head(20).to_string())

ids = new["F1"].index
assert ids.is_unique, "recomputed track_id index is not unique"
assert ids.isin(pilot_ids).all(), "recomputed ids are not a subset of the pilot sample"

# ------------------------------------------------------------- comparison
CHECKS = [
    # (new block, new column, pilot frame, pilot column)
    ("F1", "D_effective_100ms", pF1, "D_effective_100ms"),
    ("F1", "alpha_nonnegative", pF1, "alpha_nonnegative"),
    ("F1", "radius_gyration_um", pF1, "radius_gyration_um"),
    ("F1", "asymmetry_wagner", pF1, "asymmetry_wagner"),
    ("F1", "displacement_autocorr_normalized", pF1, "displacement_autocorr_normalized"),
    ("F1", "trajectory_complexity_index", pF1, "trajectory_complexity_index"),
    ("F2", "time_frac_immobile", pF2, "time_frac_immobile"),
    ("F2", "time_frac_confined", pF2, "time_frac_confined"),
    ("F2", "time_frac_free", pF2, "time_frac_free"),
    ("F2", "time_frac_directed", pF2, "time_frac_directed"),
    ("F2", "occupancy_entropy", pF2, "occupancy_entropy"),
    ("F2", "global_D_dcmss_gap_aware_time_weighted_mean", pF2,
     "global_D_dcmss_gap_aware_time_weighted_mean"),
    ("F2", "global_mss_slope_median", pF2, "global_mss_slope_median"),
    ("F3", "switching_rate_per_s", pF3, "switching_rate_per_s"),
    ("F3", "longest_run_fraction", pF3, "longest_run_fraction"),
    ("F3", "first_state", pF3, "first_state"),
    ("F3", "final_state", pF3, "final_state"),
    ("F3", "half_mobility_change_normalized", pF3, "half_mobility_change_normalized"),
    ("SUP", "n_transitions", pF3, "n_transitions"),
    ("SUP", "n_state_runs", pF3, "n_state_runs"),
    ("SUP", "n_toward_immobile", pF3, "n_toward_immobile"),
    ("SUP", "n_away_immobile", pF3, "n_away_immobile"),
    ("SUP", "n_immediate_reversals", pF3, "n_immediate_reversals"),
    ("SUP", "transition_entropy", pF3, "transition_entropy"),
    ("SUP", "first_state_duration_s", pF3, "first_state_duration_s"),
    ("SUP", "last_state_duration_s", pF3, "last_state_duration_s"),
    ("SUP", "dwell_median_s", pF3, "dwell_median_s"),
    ("SUP", "dwell_max_s", pF3, "dwell_max_s"),
    ("QC", "n_spots", pQC, "n_spots"),
    ("QC", "duration_s", pQC, "duration_s"),
    ("QC", "frame_interval_s", pQC, "frame_interval_s"),
    ("QC", "gap_fraction", pQC, "gap_fraction"),
    ("QC", "n_lag1_pairs", pQC, "n_lag1_pairs"),
    ("QC", "n_valid_triplets", pQC, "n_valid_triplets"),
    ("QC", "msd_logfit_r2", pQC, "msd_logfit_r2"),
    ("QC", "interpolated_msd_100ms_um2", pF1, "interpolated_msd_100ms_um2"),
]
for a in ["immobile", "confined", "free", "directed"]:
    for b in ["immobile", "confined", "free", "directed"]:
        if a != b:
            CHECKS.append(("SUP", f"transition_{a}_to_{b}_count", pF3,
                           f"transition_{a}_to_{b}_count"))
            CHECKS.append(("SUP", f"transition_{a}_to_{b}_per_s", pF3,
                           f"transition_{a}_to_{b}_per_s"))

rows = []
for block, col, ref, refcol in CHECKS:
    nd = new[block]
    if col not in nd.columns or refcol not in ref.columns:
        rows.append(dict(block=block, column=col, status="COLUMN_MISSING",
                         n=0, n_mismatch=-1, max_abs_diff=np.nan,
                         missing_pattern_match=False))
        continue
    a = nd[col]
    b = ref.loc[ids, refcol]
    if a.dtype == object or b.dtype == object:
        na, nb = a.isna(), b.isna()
        same_missing = bool((na == nb).all())
        mism = int(((a.fillna("<NA>") != b.fillna("<NA>")) & ~(na & nb)).sum())
        rows.append(dict(block=block, column=col,
                         status="OK" if mism == 0 and same_missing else "MISMATCH",
                         n=len(a), n_mismatch=mism, max_abs_diff=np.nan,
                         missing_pattern_match=same_missing))
        continue
    av = pd.to_numeric(a, errors="coerce").to_numpy(float)
    bv = pd.to_numeric(b, errors="coerce").to_numpy(float)
    na, nb = ~np.isfinite(av), ~np.isfinite(bv)
    same_missing = bool((na == nb).all())
    both = ~na & ~nb
    close = np.isclose(av[both], bv[both], rtol=RTOL, atol=ATOL)
    mism = int((~close).sum())
    mx = float(np.max(np.abs(av[both] - bv[both]))) if both.any() else 0.0
    rows.append(dict(block=block, column=col,
                     status="OK" if mism == 0 and same_missing else "MISMATCH",
                     n=int(both.sum()), n_mismatch=mism, max_abs_diff=mx,
                     missing_pattern_match=same_missing))

V = pd.DataFrame(rows)
V.to_csv(P("features", "extraction_verification.csv"), index=False)
nok = int((V.status == "OK").sum())
log(f"\nverification: {nok}/{len(V)} columns reproduce the pilot exactly "
    f"(rtol={RTOL}, atol={ATOL})")
bad = V[V.status != "OK"]
if len(bad):
    log("\nDISCREPANCIES:")
    log(bad.to_string(index=False))
else:
    log(f"max absolute difference over all numeric checks: "
        f"{V.max_abs_diff.max():.3e}")

# units / identifier sanity
log("\nunit and identifier checks:")
log(f"  index name                 : {new['F1'].index.name}")
log(f"  ids unique                 : {new['F1'].index.is_unique}")
log(f"  blocks share the index     : "
    f"{all(new[k].index.equals(ids) for k in ('F2','F3','SUP','QC'))}")
log(f"  D_effective_100ms > 0      : "
    f"{float((new['F1'].D_effective_100ms.dropna() > 0).mean()):.4f}")
log(f"  occupancies sum to 1       : {float(new['QC'].occupancy_sum_ok.mean()):.4f}")
log(f"  radius_gyration_um median  : {new['F1'].radius_gyration_um.median():.4f} um")
log(f"  duration_s median          : {new['QC'].duration_s.median():.4f} s")

log("\nStage 1a complete" if not len(bad) else "\nStage 1a FAILED - discrepancies above")
