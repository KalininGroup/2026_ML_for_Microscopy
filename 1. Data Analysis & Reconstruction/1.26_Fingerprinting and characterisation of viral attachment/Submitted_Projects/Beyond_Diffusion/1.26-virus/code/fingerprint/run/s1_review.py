"""Stage 1 - independent verification and audit of the existing feature pipeline.

Re-derives every quantitative claim in the brief from the saved outputs and the
cleaned dataset, and writes a machine-readable verification table plus the
feature catalogue. Nothing upstream is modified.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import config as C
from vfp import io

warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 220, "display.max_columns", 60)

CHECKS: list[dict] = []


def check(name: str, reported, observed, ok=None, tol=None, note=""):
    if ok is None:
        if reported is None:
            ok = True
        elif isinstance(reported, (int, float)) and isinstance(observed, (int, float, np.floating, np.integer)):
            t = tol if tol is not None else (0 if isinstance(reported, int) else 0.01)
            ok = abs(float(observed) - float(reported)) <= t
        else:
            ok = reported == observed
    CHECKS.append({"check": name, "reported": reported, "observed": observed,
                   "match": bool(ok), "note": note})
    flag = "OK  " if ok else "DIFF"
    rep = "" if reported is None else f"reported={reported} "
    print(f"  [{flag}] {name}: {rep}observed={observed}" + (f"  ({note})" if note else ""))
    return ok


def main() -> int:
    out = C.ensure_out()
    rev = out / "review"
    print("=" * 92)
    print("STAGE 1 - verification of the existing feature-development pipeline")
    print("=" * 92)

    # ------------------------------------------------------- 1. cleaned data
    print("\n[1] Cleaned dataset (Dataset A/B/C)")
    tracks = io.load_cleaned_tracks("all")
    segs = io.load_cleaned_segments("all", "All")
    land = io.load_cleaned_tracks("landing")
    R = C.REFERENCE_CLAIMS
    check("Dataset A trajectories", R["dataset_A_tracks"], len(tracks))
    check("Dataset A unique track_id", True, bool(tracks.track_id.is_unique))
    check("Landing (Dataset B/C) trajectories", R["dataset_B_landing"], len(land))
    check("Non-landing trajectories", R["dataset_A_non_landing"],
          int((~tracks.in_land_analysis.astype(bool)).sum()))
    check("All-analysis segments", R["dataset_A_all_segments"], len(segs))
    check("Experimental wells", R["n_wells"], int(tracks.well_id.nunique()))
    n_spots = int(tracks.n_spots.sum())
    check("Detected positions (millions)", 19.95, round(n_spots / 1e6, 2), tol=0.02,
          note=f"{n_spots:,} spots")
    check("Landing subset of A", True,
          bool(set(land.track_id).issubset(set(tracks.track_id))))

    # cleaning thresholds actually applied
    cfgp = C.CLEANED / "config" / "cleaning_config.json"
    clean_cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {}
    for k, v in [("MIN_SPOTS", 20), ("MIN_DURATION_S", 0.25), ("MAX_GAP_FRAC", 0.20),
                 ("MAX_UNCLASSIFIED_FRAC", 0.0), ("LOCAL_WINDOW_S", 0.5),
                 ("BAD_WINDOW_GAP_THRESHOLD", 0.30), ("MAX_BAD_WINDOW_FRAC", 0.10)]:
        check(f"cleaning config {k}", v, clean_cfg.get(k))
    check("cleaning observed min n_spots >= 20", True, bool(tracks.n_spots.min() >= 20),
          note=f"min={tracks.n_spots.min()}")
    check("cleaning observed min duration >= 0.25 s", True,
          bool(tracks.duration_s.min() >= 0.25), note=f"min={tracks.duration_s.min():.4f}")
    check("cleaning observed max gap fraction <= 0.20", True,
          bool(tracks.gap_fraction.max() <= 0.20 + 1e-9),
          note=f"max={tracks.gap_fraction.max():.4f}")

    # ------------------------------------------------- 2. screening sample
    print("\n[2] Screening sample and candidate catalogue")
    fs_raw = io.load_fingerprints(augmented=False, derived=False)
    check("Screening sample size", R["screen_sample"], len(fs_raw.index))
    check("F1 candidate descriptors", R["candidates_F1"], fs_raw.F1.shape[1])
    check("F2 candidate descriptors", R["candidates_F2"], fs_raw.F2.shape[1])
    check("F3 candidate descriptors", R["candidates_F3"], fs_raw.F3.shape[1])
    check("Total candidates", R["candidates_total"],
          fs_raw.F1.shape[1] + fs_raw.F2.shape[1] + fs_raw.F3.shape[1])
    status = pd.read_csv(C.SCREEN_DIR / "sample_extraction_status.csv")
    check("All sampled tracks extracted", True, bool(status.extraction_success.all()),
          note=f"{int(status.extraction_success.sum())}/{len(status)}")
    errs = pd.read_csv(C.SCREEN_DIR / "extraction_errors.csv")
    check("Extraction errors", 0, len(errs))

    # sample is a subset of Dataset A, proportional by well
    check("Sample subset of Dataset A", True,
          bool(set(fs_raw.index).issubset(set(tracks.track_id))))
    pop = tracks.groupby("well_id").size()
    smp = fs_raw.meta.groupby("well_id").size()
    quota = pop * len(fs_raw.index) / len(tracks)
    maxdev = float((smp.reindex(pop.index).fillna(0) - quota).abs().max())
    check("Well allocation within 1 of proportional quota", True, maxdev <= 1.0,
          note=f"max |N_sample - quota| = {maxdev:.3f}")

    # single/multi state composition
    nds = fs_raw.F2["n_distinct_states"]
    single_pct = 100.0 * (nds == 1).mean()
    check("Single-state trajectories [%]", R["single_state_pct"], round(single_pct, 2), tol=0.01)
    check("Multi-state trajectories", R["multi_state_n"], int((nds > 1).sum()))

    # ------------------------------------------------- 3. corrections / additions
    print("\n[3] Corrections and additional descriptors")
    fs = io.load_fingerprints(augmented=True, derived=False)
    add = {b: pd.read_parquet(C.RELY_DIR / f"{b}_additions.parquet") for b in C.BLOCKS}
    n_add = sum(v.shape[1] for v in add.values())
    check("Additional descriptors", R["additions_total"], n_add,
          note=" + ".join(f"{b}:{v.shape[1]}" for b, v in add.items()))
    check("Catalogue after corrections", R["catalogue_total"],
          R["candidates_total"] + n_add)
    check("Augmented index matches screening", True, bool(fs.index.equals(fs_raw.index)))
    for b in C.BLOCKS:
        base, aug = fs_raw.blocks[b], fs.blocks[b]
        same = all(
            np.allclose(pd.to_numeric(base[c], errors="coerce").astype(float),
                        pd.to_numeric(aug[c], errors="coerce").astype(float), equal_nan=True)
            if pd.api.types.is_numeric_dtype(base[c])
            else base[c].astype(str).equals(aug[c].astype(str))
            for c in base.columns)
        check(f"{b}: original columns preserved unchanged in augmented table", True, same)
    cerr = pd.read_csv(C.RELY_DIR / "correction_errors.csv")
    check("Correction errors", 0, len(cerr))

    # availability of the key additions
    av = io.availability(io.finite_frame(pd.concat(add.values(), axis=1)))
    for col, rep in [("interpolated_msd_50ms_um2", 100.0),
                     ("interpolated_msd_100ms_um2", 100.0),
                     ("interpolated_msd_200ms_um2", 99.96),
                     ("displacement_autocorr_normalized", None),
                     ("alpha_nonnegative", None),
                     ("trajectory_complexity_index", None),
                     ("half_mobility_change_normalized", 98.86),
                     ("third_mobility_change_normalized", 88.22),
                     ("fixed500ms_mobility_change_normalized", 68.50)]:
        check(f"availability {col} [%]", rep, round(float(av[col]), 2), tol=0.01)
    msd50_before = round(float(io.availability(io.finite_frame(fs_raw.F1))["msd_50ms_um2"]), 2)
    check("availability msd_50ms_um2 before interpolation [%]", 39.04, msd50_before, tol=0.01)

    # derived descriptors
    fsd = io.load_fingerprints(augmented=True, derived=True)
    avd = io.availability(io.finite_frame(fsd.F1))
    check("availability step_cv_robust [%]", 99.76, round(float(avd["step_cv_robust"]), 2), tol=0.01)
    check("availability D_effective_100ms [%]", 100.0,
          round(float(avd["D_effective_100ms"]), 2), tol=0.01)
    d100 = fsd.F1["D_effective_100ms"]
    check("D_effective_100ms == interpolated_msd_100ms/0.4", True,
          bool(np.allclose(d100.dropna(),
                           (fsd.F1["interpolated_msd_100ms_um2"] / 0.4).dropna())))

    # ----------------------------------------- 4. diffusion-coefficient investigation
    print("\n[4] Original diffusion coefficient: units and gap handling")
    sd = pd.read_parquet(C.RELY_DIR / "segment_D_corrected.parquet")
    check("Screened segments", R["segments_screened"], len(sd))
    testable = sd[(sd.D_original > 0) & np.isfinite(sd.D_reproduced_compressed_per_frame)]
    match_c = np.isclose(testable.D_original, testable.D_reproduced_compressed_per_frame,
                         rtol=1e-5, atol=1e-12)
    check("Compressed-time (frame-unit) reproduction [%]", R["compressed_reproduction_pct"],
          round(100 * match_c.mean(), 2), tol=0.15,
          note=f"{int(match_c.sum())}/{len(testable)} testable segments")
    testable_a = sd[(sd.D_original > 0) & np.isfinite(sd.D_reproduced_aware_per_frame)]
    match_a = np.isclose(testable_a.D_original, testable_a.D_reproduced_aware_per_frame,
                         rtol=1e-5, atol=1e-12)
    check("Gap-aware frame-unit reproduction [%]", None, round(100 * match_a.mean(), 2),
          ok=True, note="lower than compressed -> original compresses missing frames")
    # per-second reproduction would require D_original/dt; confirm the unit discrepancy
    sd2 = sd[(sd.D_original > 0) & np.isfinite(sd.D_reproduced_compressed_per_frame)]
    ratio = (sd2.D_reproduced_compressed_per_frame / sd2.D_original).median()
    check("median reproduced/original ratio (frame units)", 1.0, round(float(ratio), 6), tol=1e-3)

    # gap-aware relative change, gappy segments only
    g = sd[sd.gap_fraction > 0].copy()
    g["rel_pct"] = 100 * (g.D_dcmss_gap_aware /
                          g.D_original_corrected_units.where(g.D_original_corrected_units > 0) - 1)
    med = g.groupby("state").rel_pct.median()
    for st, rep in [("confined", -6.22), ("directed", -5.33), ("free", -4.58), ("immobile", -0.76)]:
        check(f"median gap-aware D change, {st} (gappy) [%]", rep,
              round(float(med.get(st, np.nan)), 2), tol=0.02)
    gapfree = sd[sd.gap_fraction == 0]
    gf = 100 * (gapfree.D_dcmss_gap_aware /
                gapfree.D_original_corrected_units.where(gapfree.D_original_corrected_units > 0) - 1)
    check("median gap-aware D change, gap-free segments [%]", 0.0,
          round(float(gf.median()), 3), tol=0.01,
          note="gap-free segments are unaffected, as expected")
    check("segments containing gaps [%]", None, round(100 * (sd.gap_fraction > 0).mean(), 2),
          ok=True)

    # ------------------------------------------------- 5. numerical validation
    print("\n[5] Numerical validation of descriptor distributions")
    F1 = io.finite_frame(fs.F1)
    check("Trajectories with negative alpha", R["negative_alpha"], int((F1.alpha < 0).sum()),
          tol=5)
    neg = F1.alpha < 0
    dom = fs.F2.dominant_state
    check("Negative alpha dominated by immobile [%]", None,
          round(100 * (dom[neg] == "immobile").mean(), 1), ok=True)
    check("trajectory_complexity_index > 2", None,
          int((F1.trajectory_complexity_index > 2).sum()), ok=True,
          note="finite-sample estimator, not a literal fractal dimension")
    check("trappedness_proxy_raw < 0", None, int((F1.trappedness_proxy_raw < 0).sum()), ok=True)
    check("|displacement_autocorr_lag1| > 1 (original)", None,
          int((F1.displacement_autocorr_lag1.abs() > 1).sum()), ok=True,
          note="inconsistent numerator/denominator populations")
    check("|displacement_autocorr_normalized| > 1 (corrected)", 0,
          int((F1.displacement_autocorr_normalized.abs() > 1).sum()),
          note="corrected estimator is bounded in [-1, 1]")
    check("alpha_nonnegative >= 0 everywhere", True,
          bool((F1.alpha_nonnegative.dropna() >= 0).all()))
    r2 = io.finite_frame(fs.QC)["msd_logfit_r2"]
    check("median MSD log-fit R^2, immobile-dominant", None,
          round(float(r2[dom == "immobile"].median()), 3), ok=True)
    check("median MSD log-fit R^2, free-dominant", None,
          round(float(r2[dom == "free"].median()), 3), ok=True)
    # occupancy composition
    occ = fs.F2[[f"time_frac_{s}" for s in C.STATES]]
    check("time occupancies sum to 1", True,
          bool(np.allclose(occ.sum(axis=1), 1.0, atol=1e-8)),
          note=f"max |sum-1| = {float((occ.sum(axis=1)-1).abs().max()):.2e}")

    # ------------------------------------------------- 6. correlation screening
    print("\n[6] Correlation and redundancy screening")
    hp = pd.read_csv(C.SCREEN_DIR / "high_correlation_pairs.csv")
    check("High-correlation pairs (|rho| >= 0.90)", R["high_corr_pairs"], len(hp), tol=25)
    check("All reported pairs exceed threshold", True, bool((hp.abs_rho >= 0.90).all()))
    # mobility vs duration
    QC = io.finite_frame(fs.QC)
    rho_dur = spearmanr(F1.D_app_lag1, QC.duration_s, nan_policy="omit").statistic
    check("Spearman(D_app_lag1, duration_s)", R["D_duration_spearman"],
          round(float(rho_dur), 3), tol=0.02)
    rows = []
    for key, series in [("dominant_state", dom),
                        ("condition", fs.meta.condition),
                        ("well_id", fs.meta.well_id),
                        ("state_count_group", fs.meta.state_count_group)]:
        for lvl, idx in series.groupby(series).groups.items():
            sub_x = F1.D_app_lag1.loc[idx]; sub_y = QC.duration_s.loc[idx]
            ok = sub_x.notna() & sub_y.notna()
            if ok.sum() >= 30:
                rows.append({"grouping": key, "group": str(lvl), "N": int(ok.sum()),
                             "rho": float(spearmanr(sub_x[ok], sub_y[ok]).statistic)})
    subg = pd.DataFrame(rows)
    subg.to_csv(rev / "mobility_duration_subgroups.csv", index=False)
    check("Negative D-duration association in every well", True,
          bool((subg.loc[subg.grouping == "well_id", "rho"] < 0).all()),
          note=f"max rho = {subg.loc[subg.grouping=='well_id','rho'].max():.3f}")
    check("Negative D-duration association in every dominant state", True,
          bool((subg.loc[subg.grouping == "dominant_state", "rho"] < 0).all()))
    check("Negative D-duration association in every condition", True,
          bool((subg.loc[subg.grouping == "condition", "rho"] < 0).all()))
    # also for the chosen primary mobility descriptor
    rho_eff = spearmanr(fsd.F1.D_effective_100ms, QC.duration_s, nan_policy="omit").statistic
    check("Spearman(D_effective_100ms, duration_s)", None, round(float(rho_eff), 3), ok=True)

    # subgroup correlation examples
    rho_am = spearmanr(F1.alpha, F1.mss_slope, nan_policy="omit").statistic
    check("Spearman(alpha, mss_slope) pooled", 0.91, round(float(rho_am), 2), tol=0.03)
    F3 = io.finite_frame(fs.F3)
    multi = nds > 1
    rho_sw = spearmanr(F3.switching_rate_per_s, F3.n_transitions, nan_policy="omit").statistic
    rho_sw_m = spearmanr(F3.switching_rate_per_s[multi], F3.n_transitions[multi],
                         nan_policy="omit").statistic
    check("Spearman(switching_rate, n_transitions) pooled", None, round(float(rho_sw), 3), ok=True)
    check("Spearman(switching_rate, n_transitions) multi-state only", None,
          round(float(rho_sw_m), 3), ok=True,
          note="sign reverses within multi-state subset")

    # --------------------------------------------- 7. reliability experiments
    print("\n[7] Artificial-gap and trajectory-length experiments")
    refs = pd.read_parquet(C.RELY_DIR / "reliability_reference_features.parquet")
    trials = pd.read_parquet(C.RELY_DIR / "reliability_trial_features.parquet")
    gref = refs[refs.experiment == "gaps"]
    gtri = trials[trials.experiment == "gaps"]
    check("Gap reference windows", R["gap_references"], int(gref.reference_id.nunique()),
          note="fewer than 192 because long directed tracks are scarce")
    check("Artificial-gap trials", R["gap_trials"], len(gtri))
    lref = refs[refs.experiment == "length"]
    ltri = trials[trials.experiment == "length"]
    check("Length reference windows (100 spots)", R["length_refs_100"],
          int(lref[lref.stratum == "100"].reference_id.nunique()))
    check("Length reference windows (200 spots)", R["length_refs_200"],
          int(lref[lref.stratum == "200"].reference_id.nunique()))
    check("Shortening trials", R["length_trials"], len(ltri))
    check("Total reference windows", R["downsampling_refs"], len(refs))
    check("Reliability errors", 0, len(pd.read_csv(C.RELY_DIR / "reliability_errors.csv")))
    check("Gap references are gap-free", True, bool((gref.actual_gap_fraction == 0).all()))
    check("Directed long-reference scarcity", None,
          int(lref[(lref.state == "directed") & (lref.stratum == "200")].reference_id.nunique()),
          ok=True, note="directed 200-spot references")
    cov = pd.read_csv(C.RELY_DIR / "reference_sampling_coverage.csv")
    cov.to_csv(rev / "reference_sampling_coverage_copy.csv", index=False)
    # endpoints preserved and duration preserved under gaps
    jj = gtri.merge(gref[["reference_id", "duration_s"]], on="reference_id",
                    suffixes=("", "_ref"))
    check("Gap trials preserve observation duration", True,
          bool(np.allclose(jj.duration_s, jj.duration_s_ref, rtol=1e-9)))
    check("Gap trials failing cleaning criteria [%]", None,
          round(100 * (~gtri.passes_basic_cleaning).mean(), 2), ok=True,
          note="retained in the analysis; failures are informative")

    # shortening effect on apparent D
    rsum = pd.read_csv(C.RELY_DIR / "reliability_summary.csv")
    sl = rsum[(rsum.experiment == "length") & (rsum.feature == "D_app_lag1") &
              (rsum.state == "all")]
    check("Shortening: mean apparent-D bias is not systematically positive", True,
          bool((sl.bias <= 0).mean() >= 0.5),
          note=f"{int((sl.bias<=0).sum())}/{len(sl)} settings have non-positive bias")
    sl[["stratum", "level", "N_references_paired", "bias", "MAE",
        "median_abs_relative_pct", "mean_within_reference_sd"]].to_csv(
        rev / "shortening_apparent_D_bias.csv", index=False)

    # outlier dominance
    orev = pd.read_csv(C.RELY_DIR / "reliability_outlier_review.csv")
    check("Outlier review table present", True, len(orev) > 0,
          note=f"{len(orev)} rows; worst-reference share of squared error recorded")
    if "share_of_squared_error" in orev.columns:
        check("Worst single reference share of squared error (max) [%]", 76.0,
              round(100 * float(orev.share_of_squared_error.max()), 1), tol=6.0)

    # --------------------------------------------- 8. downsampling experiment
    print("\n[8] Temporal downsampling experiment")
    dtri = io.load_downsampling("downsampling_trials")
    dbase = io.load_downsampling("downsampling_matched_baselines")
    dman = pd.read_csv(C.DOWN_DIR / "reference_manifest.csv")
    check("Downsampling reference windows", R["downsampling_refs"], len(dman))
    check("Distinct reference trajectories", R["downsampling_tracks"],
          int(dman.track_id.nunique()))
    check("Paired downsampling comparisons", R["downsampling_pairs"], len(dtri))
    check("Baselines aligned with trials", True, bool(dbase.pair_id.equals(dtri.pair_id)))
    rr = pd.read_csv(C.DOWN_DIR / "reference_reproduction.csv")
    check("Reference D reproduced before downsampling", True, bool(rr.match.all()),
          note=f"{int(rr.match.sum())}/{len(rr)}")
    check("Downsampling errors", 0, len(pd.read_csv(C.DOWN_DIR / "downsampling_errors.csv")))
    check("Matched baseline spans identical physical time", True,
          bool(np.allclose((dtri.n_coarse - 1) * dtri.dt_downsampled_s,
                           (dtri.n_fine - 1) * dtri.dt_original_s, rtol=1e-8)))

    dsum = pd.read_csv(C.DOWN_DIR / "downsampling_summary.csv")
    sel = dsum[(dsum.population == "all_attempts") & (dsum.source_experiment == "length") &
               (dsum.stratum == "200") & (dsum.state == "all") & (dsum.factor == 2)]
    sel = sel.set_index("feature")
    for feat, rep_rel, rep_rmse, label in [
            ("D_app_lag1", 21.60, 0.360, "apparent D"),
            ("D_dcmss_gap_aware_whole_um2_s", 31.12, 0.188, "gap-aware DC-MSS D"),
            ("D_common_lags_um2_s", 2.92, 0.039, "common-lag D")]:
        check(f"downsampling f2/200sp median |rel| {label} [%]", rep_rel,
              round(float(sel.loc[feat, "median_abs_relative_pct"]), 2), tol=0.02)
        check(f"downsampling f2/200sp RMSE/IQR {label}", rep_rmse,
              round(float(sel.loc[feat, "RMSE_over_IQR"]), 3), tol=0.002)
    keep = ["interpolated_msd_100ms_um2", "interpolated_msd_200ms_um2", "radius_gyration_um",
            "asymmetry_wagner", "alpha_nonnegative", "displacement_autocorr_normalized",
            "trajectory_complexity_index", "step_cv_robust",
            "temporal__half_mobility_change_normalized"]
    extra = sel.reindex(keep)[["median_abs_relative_pct", "RMSE_over_IQR",
                               "trial_available_pct"]]
    print("\n  Downsampling factor 2, 200-spot references, all states:")
    print(extra.round(3).to_string())
    extra.to_csv(rev / "downsampling_factor2_200spots.csv")

    # joint error correlation
    ec = pd.read_csv(C.DOWN_DIR / "downsampling_error_correlations.csv")
    strong = ec[(ec.rho.abs() >= 0.5) & ec.rho.notna()]
    check("Joint descriptor errors are correlated", True, len(strong) > 0,
          note=f"{len(strong)} feature pairs with |rho| >= 0.5 in downsampling errors")
    gap_err = pd.read_csv(C.RELY_DIR / "empirical_gap_error_summary.csv")
    check("Empirical gap error summary present", True, len(gap_err) > 0,
          note=f"{len(gap_err)} rows")

    # --------------------------------------------------------------- write out
    res = pd.DataFrame(CHECKS)
    res.to_csv(rev / "verification_checks.csv", index=False)
    n_ok, n = int(res.match.sum()), len(res)
    print("\n" + "=" * 92)
    print(f"VERIFICATION: {n_ok}/{n} checks matched")
    if n_ok < n:
        print("\nDiscrepancies:")
        print(res[~res.match].to_string(index=False))
    json.dump(C.versions(), open(rev / "environment.json", "w"), indent=2)
    print(f"\nWritten to {rev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
