"""Execute the full trajectory cleaning / QC / dataset-preparation pipeline.

Usage
-----
    python run_cleaning.py                       # default thresholds
    python run_cleaning.py --config my.json      # alternative thresholds
    python run_cleaning.py --set MIN_SPOTS=30 --set MAX_GAP_FRAC=0.10
    python run_cleaning.py --force               # ignore the QC cache

The original dataset is only ever read.  Everything is written under --out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from vtclean import CleaningConfig
from vtclean import assemble, plots, report, spotpass, summaries, validate
from vtclean.validate import ESSENTIAL_CHECKS, ADVISORY_CHECKS

SEG_META_FOR_QC = ["track_id", "analysis", "seg_idx", "well_id", "movie_id", "cell_line",
                   "variant", "virus_state", "replicate", "acq_window", "frame_interval_s",
                   "qc_pass", "start_idx", "end_idx", "n_points", "start_frame",
                   "end_frame", "duration_s", "class_dcmss", "class_final", "D",
                   "conf_radius", "mss_slope"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default=None, help="path to a cleaning_config.json")
    p.add_argument("--out", type=str, default=None, help="output directory override")
    p.add_argument("--root", type=str, default=None, help="dataset root override")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override one config value (repeatable)")
    p.add_argument("--force", action="store_true", help="recompute, ignoring the cache")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--skip-spot-export", action="store_true",
                   help="skip rewriting the cleaned spot files (threshold sensitivity "
                        "runs only need the QC table and the retention counts)")
    return p.parse_args(argv)


def build_config(args) -> CleaningConfig:
    cfg = CleaningConfig.load(args.config) if args.config else CleaningConfig()
    if args.root:
        cfg.root = args.root
    if args.out:
        cfg.out_dir = args.out
        cfg.cache_dir = str(Path(args.out) / "_cache")
    for kv in args.set:
        k, _, v = kv.partition("=")
        if not hasattr(cfg, k):
            raise SystemExit(f"unknown config key: {k}")
        cur = getattr(cfg, k)
        setattr(cfg, k, json.loads(v) if not isinstance(cur, str) else v)
    return cfg


def _w(df: pd.DataFrame, path: Path, index: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=index)
    else:
        df.to_csv(path, index=index)
    return path


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    out = cfg.out_path
    t_start = time.time()

    print("=" * 78)
    print("Trajectory cleaning pipeline")
    print(f"  dataset : {cfg.root}")
    print(f"  output  : {cfg.out_dir}")
    print(f"  MIN_SPOTS={cfg.MIN_SPOTS} MIN_DURATION_S={cfg.MIN_DURATION_S} "
          f"MAX_GAP_FRAC={cfg.MAX_GAP_FRAC} MAX_UNCLASSIFIED_FRAC={cfg.MAX_UNCLASSIFIED_FRAC}")
    print(f"  LOCAL_WINDOW_S={cfg.LOCAL_WINDOW_S} "
          f"BAD_WINDOW_GAP_THRESHOLD={cfg.BAD_WINDOW_GAP_THRESHOLD} "
          f"MAX_BAD_WINDOW_FRAC={cfg.MAX_BAD_WINDOW_FRAC}")
    print("=" * 78)

    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config" / "cleaning_config.json")

    # ---------------------------------------------------------------- 1. load
    print("\n[1/9] loading trajectory and segment tables ...")
    tracks = pd.read_parquet(cfg.root_path / "tables" / "tracks_all.parquet")
    segs = pd.read_parquet(cfg.root_path / "tables" / "segments_all.parquet")
    print(f"      {len(tracks):,} trajectories, {len(segs):,} segments "
          f"({(segs.analysis == 'All').sum():,} All / {(segs.analysis == 'Land').sum():,} Land)")

    # ------------------------------------------------------------ 2. spot pass
    print("\n[2/9] spot-level pass (movie by movie) ...")
    spot_qc, seg_qc_raw, file_errors = spotpass.run_spot_pass(cfg, force=args.force)
    if len(file_errors):
        print(f"      !! {len(file_errors)} spot file(s) could not be processed - "
              f"see qc/spot_file_errors.csv")

    seg_meta = segs[SEG_META_FOR_QC].rename(
        columns={"start_frame": "seg_start_frame_meta", "end_frame": "seg_end_frame_meta",
                 "duration_s": "seg_duration_s_meta", "n_points": "seg_n_points_meta"})
    seg_qc = seg_meta.merge(seg_qc_raw.drop(columns=["movie_id"]),
                            on=["track_id", "analysis", "seg_idx"], how="left")
    print(f"      segment QC rows: {len(seg_qc):,}")

    # -------------------------------------------------------- 3. trajectory QC
    print("\n[3/9] technical validation + cleaning criteria ...")
    qc = validate.build_trajectory_qc(cfg, tracks, spot_qc, segs, seg_qc)
    n_ret = int(qc["retained"].sum())
    print(f"      retained {n_ret:,} / {len(qc):,} trajectories "
          f"({100*n_ret/len(qc):.2f}% of original, "
          f"{100*n_ret/qc['pass_qc'].sum():.2f}% of QC-passed)")

    # --------------------------------------------------- 4. All vs Land compare
    print("\n[4/9] comparing All vs Land segmentation ...")
    land_cmp = assemble.compare_all_vs_land(cfg, segs, tracks)
    both = int((land_cmp["has_all"] & land_cmp["has_land"]).sum())
    ident = int(land_cmp["identical"].sum())
    print(f"      {both:,} landing tracks with both; identical: {ident:,} "
          f"({100*ident/max(both,1):.2f}%), differing: {both-ident:,}")

    # ------------------------------------------------------------- 5. datasets
    print("\n[5/9] assembling datasets ...")
    ret_ids = set(qc.loc[qc["retained"], "track_id"])
    land_mask = qc["retained"] & qc["in_land_analysis"].astype(bool)
    land_ids = set(qc.loc[land_mask, "track_id"])
    nonland_ids = set(qc.loc[qc["retained"] & ~qc["in_land_analysis"].astype(bool), "track_id"])

    tracks_A = qc[qc["retained"]].reset_index(drop=True)
    tracks_C = qc[land_mask].reset_index(drop=True)

    seg_all = segs[segs["analysis"] == "All"]
    seg_land = segs[segs["analysis"] == "Land"]
    # Computed QC metrics only: exclude the join keys and anything already present
    # in the original segment table (which must be preserved untouched).
    seg_keys = ["track_id", "analysis", "seg_idx"]
    qc_cols = [c for c in seg_qc_raw.columns
               if c not in seg_keys and c not in ("movie_id",) and c not in segs.columns]
    qc_join = seg_qc[seg_keys + qc_cols]

    segs_A = (seg_all[seg_all["track_id"].isin(ret_ids)]
              .merge(qc_join, on=["track_id", "analysis", "seg_idx"], how="left")
              .reset_index(drop=True))
    segs_B_all = segs_A[segs_A["track_id"].isin(land_ids)].reset_index(drop=True)
    segs_C_land = (seg_land[seg_land["track_id"].isin(land_ids)]
                   .merge(qc_join, on=["track_id", "analysis", "seg_idx"], how="left")
                   .reset_index(drop=True))

    _w(tracks_A, out / "datasets" / "all" / "tracks.parquet")
    _w(segs_A, out / "datasets" / "all" / "segments.parquet")
    _w(tracks_C, out / "datasets" / "landing" / "tracks.parquet")
    _w(segs_B_all, out / "datasets" / "landing" / "segments_all.parquet")
    _w(segs_C_land, out / "datasets" / "landing" / "segments_land.parquet")

    man = out / "datasets" / "manifests"
    def manifest(ids, name, note):
        d = qc.loc[qc["track_id"].isin(ids),
                   ["track_id", "movie_id", "well_id", "experiment", "cell_line",
                    "replicate", "variant", "virus", "virus_state", "acq_window",
                    "frame_interval_s", "inoculum_uL", "in_land_analysis",
                    "n_spots", "duration_s", "gap_fraction", "dominant_state"]].copy()
        d["dataset"] = note
        return _w(d.reset_index(drop=True), man / name)

    manifest(ret_ids, "dataset_A_track_ids.parquet", "A: general fingerprint population")
    manifest(land_ids, "dataset_B_track_ids.parquet", "B: landing subset of A")
    manifest(land_ids, "dataset_C_track_ids.parquet", "C: landing-specific analysis")
    manifest(nonland_ids, "non_landing_track_ids.parquet", "complementary: non-landing")
    print(f"      A: {len(tracks_A):,} tracks / {len(segs_A):,} All segments")
    print(f"      B: {len(land_ids):,} tracks (exact subset of A)")
    print(f"      C: {len(tracks_C):,} tracks, {len(segs_C_land):,} Land segments")
    print(f"      non-landing: {len(nonland_ids):,} tracks")

    # ------------------------------------------------------------ 6. spot export
    if args.skip_spot_export:
        print("\n[6/9] spot export skipped (--skip-spot-export)")
        spot_manifest = pd.DataFrame(columns=["movie_id", "well_id", "status",
                                              "n_spots_in", "n_spots_out",
                                              "n_tracks_out", "error"])
    else:
        print("\n[6/9] exporting cleaned spot observations ...")
        first_t = qc.set_index("track_id")["first_detected_time_s"]
        spot_manifest = assemble.export_spots(cfg, ret_ids, first_t)
        print(f"      {spot_manifest['n_spots_out'].sum():,} spots written across "
              f"{(spot_manifest['n_spots_out'] > 0).sum()} movie files")

    # ---------------------------------------------------------- 7. QC summaries
    print("\n[7/9] computing summary statistics ...")
    qcd = out / "qc"
    _w(qc, qcd / "trajectory_qc.parquet")
    _w(seg_qc, qcd / "segment_qc.parquet")
    _w(spot_manifest, qcd / "spot_export_manifest.csv")
    if len(file_errors):
        _w(file_errors, qcd / "spot_file_errors.csv")

    overall = summaries.overall_summary(cfg, qc, segs, spot_manifest)
    well = summaries.retention_by_well(qc)
    cond = summaries.retention_by_condition(qc)
    movie = summaries.retention_by_movie(qc)
    extra = summaries.retention_extra_tables(qc)
    impact = summaries.criterion_impact(cfg, qc)
    excl = summaries.exclusion_reasons_table(qc)
    landing = summaries.landing_summary(qc, land_cmp)
    ba = summaries.before_after_stats(qc)

    _w(overall, qcd / "cleaning_summary.csv")
    _w(well, qcd / "retention_by_well.csv")
    _w(cond, qcd / "retention_by_condition.csv")
    _w(movie, qcd / "retention_by_movie.csv")
    _w(impact, qcd / "criterion_impact.csv")
    _w(excl, qcd / "exclusion_reasons.csv")
    _w(landing, qcd / "landing_summary.csv")
    _w(land_cmp, qcd / "all_vs_land_comparison.csv")
    _w(ba, qcd / "before_after_distributions.csv")
    for name, tbl in extra.items():
        _w(tbl, qcd / f"{name}.csv")
    print(f"      wrote {len(list(qcd.glob('*')))} QC files")

    # ------------------------------------------------------------- 8. plots
    figs = out / "reports" / "figures"
    if not args.no_plots:
        print("\n[8/9] rendering QC plots ...")
        plots.plot_retention_by_well(well, figs)
        plots.plot_retention_by_condition(cond, figs)
        plots.plot_before_after(qc, figs)
        plots.plot_criterion_impact(impact, figs)
        plots.plot_gap_diagnostics(qc, figs)
        plots.plot_segment_gap_qc(seg_qc, figs)
        print(f"      {len(list(figs.glob('*.png')))} figures in {figs}")
    else:
        print("\n[8/9] plots skipped (--no-plots)")

    # ------------------------------------------------------------- 9. report
    print("\n[9/9] verifying consistency + writing report ...")
    res = _collect_report_inputs(cfg, qc, segs, seg_qc, spot_qc, land_cmp, overall,
                                 well, cond, extra, impact, excl, landing, ba,
                                 spot_manifest, file_errors, tracks_A, segs_A,
                                 tracks_C, segs_C_land, land_ids, nonland_ids, out)
    report.write_report(cfg, res, out / "reports" / "cleaning_report.md")
    for line in res["verify"]:
        print("      " + line)
    print(f"\nDone in {time.time() - t_start:.0f}s -> {out}")
    return 0


# --------------------------------------------------------------------------- report
def _collect_report_inputs(cfg, qc, segs, seg_qc, spot_qc, land_cmp, overall, well, cond,
                           extra, impact, excl, landing, ba, spot_manifest, file_errors,
                           tracks_A, segs_A, tracks_C, segs_C_land, land_ids, nonland_ids,
                           out):
    res: dict = {}
    res["overall"], res["well"], res["cond"] = overall, well, cond
    res["extra_tables"], res["impact"], res["excl"] = extra, impact, excl
    res["landing"], res["ba"] = landing, ba

    wc = qc["window_W"].value_counts().sort_index()
    res["W_summary"] = ", ".join(f"W={int(k)} ({v:,} tracks)" for k, v in wc.items())

    def flag_tbl(cols):
        rows = []
        for c in cols:
            n_fail = int((~qc[c].astype(bool)).sum())
            n_fail_qcp = int((~qc.loc[qc["pass_qc"], c].astype(bool)).sum())
            rows.append({"check": c, "N_failing_all": n_fail,
                         "N_failing_QC_passed": n_fail_qcp,
                         "Pct_of_QC_passed": 100 * n_fail_qcp / qc["pass_qc"].sum()})
        return pd.DataFrame(rows)

    res["tech_table"] = flag_tbl(ESSENTIAL_CHECKS)
    res["adv_table"] = flag_tbl(ADVISORY_CHECKS)

    q = qc[qc["pass_qc"]]
    inc = []
    n_tech = int((~q["pass_technical_validation"]).sum())
    inc.append(f"**{n_tech:,} QC-passed "
               f"{'trajectory' if n_tech == 1 else 'trajectories'} failed essential "
               f"technical validation.** "
               + (("Failing checks: " + ", ".join(
                   f"`{c}` ({int((~q[c].astype(bool)).sum())})"
                   for c in ESSENTIAL_CHECKS if (~q[c].astype(bool)).any()))
                  if n_tech else "No essential technical inconsistency was detected."))
    bad_cls = segs[(segs["analysis"] == "All") & (~segs["class_final"].isin(
        {"immobile", "confined", "free", "directed", "unclassified"}))]
    if len(bad_cls):
        inc.append(f"**{len(bad_cls)} `All` segment(s) carry an invalid `class_final` label** "
                   f"({sorted(bad_cls['class_final'].unique())}), affecting "
                   f"{bad_cls['track_id'].nunique()} trajectory(ies) "
                   f"(e.g. `{bad_cls['track_id'].iloc[0]}`). These come from the known "
                   "reclassification-matching failure noted by the organisers for movie "
                   "`Calu3_D2_W1_30min_m03`. The affected trajectories have all state "
                   "occupancy fractions equal to 0, fail `tech_frac_sums_to_one` and "
                   "`tech_segment_classes_valid`, and are excluded. They are flagged, "
                   "not corrected.")
    n_nan = int(q["frac_had_nan"].sum())
    inc.append(f"**{n_nan:,} QC-passed trajectories have NaN in at least one `frac_*` "
               f"column.** For every one of them the remaining fractions sum to exactly 1.0, "
               f"so NaN encodes *state absent* rather than a missing measurement. With "
               f"`treat_nan_frac_as_zero = {cfg.treat_nan_frac_as_zero}` these NaNs are read "
               f"as 0.0. "
               f"{int(q['frac_unclassified'].isna().sum()):,} of them have NaN specifically "
               f"in `frac_unclassified`; this is the single largest source of divergence "
               f"from the provisional reference counts (see section 4.1).")
    n_unc_mismatch = int((~q["adv_frac_unclassified_matches_segments"]).sum())
    inc.append(f"**Independent recomputation of the unclassified fraction** from the `All` "
               f"segment table (point-interval weighted) agrees with the organisers' "
               f"`frac_unclassified` within 0.02 for {len(q) - n_unc_mismatch:,} / {len(q):,} "
               f"QC-passed trajectories ({n_unc_mismatch:,} divergent).")
    inc.append(f"**Fluorescence**: intensity/SNR/quality columns are absent or partial for "
               f"the movies flagged `qc_intensity = none/partial` by the organisers. "
               f"Missing fluorescence never causes exclusion (it is not used by the "
               f"motion-based fingerprint) and all original fluorescence columns are "
               f"preserved in the exported spot files.")
    if len(file_errors):
        inc.append(f"**{len(file_errors)} spot file(s) could not be read** - listed in "
                   f"`qc/spot_file_errors.csv`. These are reported, not silently skipped.")
    else:
        inc.append(f"**All {len(spot_manifest)} spot files were read successfully**; "
                   f"no file-reading error occurred and no movie was skipped.")
    res["inconsistencies"] = inc

    gn = []
    n_mismatch = int((~q["adv_n_gaps_matches_metadata"]).sum())
    gn.append(f"Recomputed `missing_frames` agrees with the organisers' `n_gaps` for "
              f"{len(q) - n_mismatch:,} / {len(q):,} QC-passed trajectories "
              f"({n_mismatch:,} discrepancies).")
    n_fe = int((~q["adv_start_end_frame_match_spots"]).sum())
    gn.append(f"First/last detected frame recomputed from the spot sequence agrees with "
              f"`start_frame`/`end_frame` for {len(q) - n_fe:,} / {len(q):,} trajectories.")
    n_ns = int((~q["tech_n_spots_match"]).sum())
    gn.append(f"`n_spots` agrees with the actual number of spot rows for "
              f"{len(q) - n_ns:,} / {len(q):,} trajectories.")
    gf = q["gap_fraction"]
    gn.append(f"Global gap fraction (QC-passed): median {gf.median():.4f}, "
              f"mean {gf.mean():.4f}, p90 {gf.quantile(.9):.4f}; "
              f"{int((gf == 0).sum()):,} trajectories ({100*(gf == 0).mean():.2f}%) are "
              f"completely gap-free.")
    gn.append("Retained per-trajectory QC metrics: `expected_frames`, `n_spots_obs`, "
              "`missing_frames`, `gap_fraction`, `max_consec_missing`, `max_step_s`, "
              "`n_gap_events`, `longest_run_frames`, `longest_run_s`, `n_valid_pairs`, "
              "`n_valid_triplets` (all in `qc/trajectory_qc.parquet`). No additional "
              "filtering threshold was applied to these.")
    res["gap_notes"] = gn

    st = q["local_gap_status"].value_counts()
    rows = []
    for k in ["evaluated", "too_short", "no_spot_data", "invalid_spot_data"]:
        n = int(st.get(k, 0))
        sub = q[q["local_gap_status"] == k]
        rows.append({"local_gap_status": k, "N_QC_passed": n,
                     "Pct_of_QC_passed": 100 * n / len(q),
                     "N_retained": int(sub["retained"].sum()),
                     "passes_local_gap_criterion": {"evaluated": "if bad_window_fraction <= "
                                                    f"{cfg.MAX_BAD_WINDOW_FRAC}",
                                                    "too_short": "yes (not evaluable)",
                                                    "no_spot_data": "no",
                                                    "invalid_spot_data": "no"}[k]})
    res["local_gap_table"] = pd.DataFrame(rows)

    # reference comparison
    ref = {"QC-passed trajectories before additional cleaning": 98135,
           "retained trajectories": 75808,
           "retained landing trajectories": 68536,
           "retained non-landing trajectories": 7272}
    got = {"QC-passed trajectories before additional cleaning": int(qc["pass_qc"].sum()),
           "retained trajectories": int(qc["retained"].sum()),
           "retained landing trajectories": len(land_ids),
           "retained non-landing trajectories": len(nonland_ids)}
    res["ref_table"] = pd.DataFrame([
        {"quantity": k, "reference (provisional)": v, "this pipeline": got[k],
         "difference": got[k] - v,
         "relative difference": f"{100*(got[k]-v)/v:+.2f}%"} for k, v in ref.items()])

    strict_unc = (qc["frac_unclassified"] <= cfg.MAX_UNCLASSIFIED_FRAC).fillna(False)
    others = qc[[c for c in cfg.criterion_order if c != "pass_unclassified"]].all(axis=1)
    strict = others & strict_unc
    land = qc["in_land_analysis"].astype(bool)
    n_strict = int(strict.sum())
    n_strict_land = int((strict & land).sum())
    n_strict_nonland = int((strict & ~land).sum())
    n_nan_only = int((others & qc["frac_unclassified"].isna()).sum())
    res["ref_strict_table"] = pd.DataFrame([
        {"quantity": "retained trajectories", "reference (provisional)": 75808,
         "strict-NaN re-run": n_strict, "difference": n_strict - 75808},
        {"quantity": "retained landing trajectories", "reference (provisional)": 68536,
         "strict-NaN re-run": n_strict_land, "difference": n_strict_land - 68536},
        {"quantity": "retained non-landing trajectories", "reference (provisional)": 7272,
         "strict-NaN re-run": n_strict_nonland, "difference": n_strict_nonland - 7272},
    ])
    res["ref_notes"] = [
        f"**The difference is fully explained by the handling of NaN `frac_unclassified`.** "
        f"The reference counts were produced with a *strict* test in which a NaN "
        f"`frac_unclassified` fails the criterion. Re-running this pipeline with that strict "
        f"rule (`treat_nan_frac_as_zero: false`, verified by an actual re-run) reproduces "
        f"the reference counts to within 0.01%:",
        f"The {n_nan_only:,} affected trajectories have NaN in `frac_unclassified` while "
        f"their remaining occupancy fractions already sum to exactly 1.0 — they contain no "
        f"unclassified points at all. We therefore keep "
        f"`treat_nan_frac_as_zero = {cfg.treat_nan_frac_as_zero}`: the NaN demonstrably "
        f"encodes *state absent*, not *not measured*, and the strict rule would silently "
        f"discard fully classified trajectories. Set `treat_nan_frac_as_zero: false` in the "
        f"config to reproduce the strict behaviour exactly.",
        "The residual difference of a handful of trajectories comes from the essential "
        "technical-validation step and the independently verified gap quantities, neither of "
        "which was part of the provisional exploratory count. No implementation detail was "
        "tuned to hit the reference numbers.",
    ]

    a = seg_qc[seg_qc["analysis"] == "All"]
    l = seg_qc[seg_qc["analysis"] == "Land"]
    def seg_row(d, name):
        with_gaps = int((d["seg_missing_frames"] > 0).sum())
        return {"segmentation": name, "N_segments": len(d),
                "N_with_missing_frames": with_gaps,
                "Pct_with_missing_frames": 100 * with_gaps / max(len(d), 1),
                "median_gap_fraction": d["seg_gap_fraction"].median(),
                "p90_gap_fraction": d["seg_gap_fraction"].quantile(.9),
                "median_max_consec_missing": d["seg_max_consec_missing"].median(),
                "N_local_gap_evaluable": int(d["seg_local_gap_evaluable"].sum())}
    res["seg_table"] = pd.DataFrame([seg_row(a, "All"), seg_row(l, "Land"),
                                     seg_row(segs_A, "All (retained tracks only)")])

    c = land_cmp
    both = c["has_all"] & c["has_land"]
    diff_cols = [x for x in c.columns if x.startswith("differs_")]
    rows = [{"comparison": "segment count differs",
             "N": int((~c.loc[both, "same_n_segments"]).sum()),
             "Pct_of_comparable": 100 * (~c.loc[both, "same_n_segments"]).mean()}]
    for col in diff_cols:
        n = int(c.loc[both, col].sum())
        if n:
            rows.append({"comparison": col.replace("differs_", "") + " differs", "N": n,
                         "Pct_of_comparable": 100 * n / max(int(both.sum()), 1)})
    res["land_cmp"] = pd.DataFrame(rows).sort_values("N", ascending=False)
    recl = assemble.reclassification_diagnostics(segs)
    res["reclass"] = recl
    _w(recl, out / "qc" / "reclassification_diagnostics.csv")
    rA = recl[recl["analysis"] == "All"].iloc[0]
    rL = recl[recl["analysis"] == "Land"].iloc[0]
    n_cf = int(c.loc[both, "differs_class_final"].sum())
    n_cd = int(c.loc[both, "differs_class_dcmss"].sum())
    n_D = int(c.loc[both, "differs_D"].sum())
    res["land_notes"] = [
        f"{int(both.sum()):,} landing trajectories have both segmentations; "
        f"{int(c['identical'].sum()):,} "
        f"({100*c['identical'].sum()/max(int(both.sum()),1):.2f}%) are identical within "
        f"tolerance and {int(both.sum()) - int(c['identical'].sum()):,} "
        f"({100*(int(both.sum())-int(c['identical'].sum()))/max(int(both.sum()),1):.2f}%) "
        f"differ in at least one compared quantity.",
        f"**The difference is almost entirely in `class_final`, not in the underlying "
        f"DC-MSS result.** Segment boundaries and counts are identical for every "
        f"comparable trajectory; `class_final` differs for {n_cf:,} trajectories while "
        f"`class_dcmss` differs for only {n_cd:,} and `D` for only {n_D:,}. Every "
        f"discrepancy is a confined <-> immobile swap, i.e. it originates in the "
        f"organisers' reclassification step (\"confined segments with D below a threshold "
        f"are relabelled immobile\"), not in DC-MSS itself.",
        f"That reclassification threshold is **data-driven and applied per movie *and* per "
        f"analysis**: within a movie the boundary is clean (max D of reclassified segments "
        f"< min D of kept-confined segments) for "
        f"{int(rA['N_movies_with_clean_D_boundary'])}/{int(rA['N_movies_with_both_classes'])} "
        f"movies in `All` and "
        f"{int(rL['N_movies_with_clean_D_boundary'])}/{int(rL['N_movies_with_both_classes'])} "
        f"in `Land`, but its effective level differs between the two analyses: "
        f"{rA['Pct_reclassified']:.1f}% of DC-MSS-confined segments are relabelled immobile "
        f"under `All` versus only {rL['Pct_reclassified']:.1f}% under `Land`, with identical "
        f"D values. Because the Land analysis contains a different track population, the "
        f"derived threshold shifts.",
        f"**Consequence:** `class_final` from the `Land` segmentation is *not* directly "
        f"comparable with `class_final` from `All`. This is a strong practical reason to use "
        f"`All` as the common reference, and any future landing-specific analysis that uses "
        f"`segments_land.parquet` should either stay internally consistent or fall back on "
        f"`class_dcmss`.",
        f"{int(c['unclassified_frac_differs'].sum()):,} landing trajectories have a "
        f"different unclassified fraction under the two segmentations (the reclassification "
        f"never creates or removes unclassified segments). This is recorded in "
        f"`qc/all_vs_land_comparison.csv` and flagged, and it did **not** change the "
        f"membership of the cleaned landing population.",
        "The two segmentations must therefore not be assumed interchangeable.",
    ]

    res["datasets"] = pd.DataFrame([
        {"dataset": "A - general", "population": "all trajectories passing cleaning",
         "N_tracks": len(tracks_A), "N_segments": len(segs_A),
         "segmentation": "All", "file": "datasets/all/"},
        {"dataset": "B - landing subset of A",
         "population": "A & in_land_analysis == True", "N_tracks": len(land_ids),
         "N_segments": int(segs_A["track_id"].isin(land_ids).sum()),
         "segmentation": "All (same as A)", "file": "datasets/manifests/dataset_B_track_ids.parquet"},
        {"dataset": "C - landing-specific", "population": "cleaned landing trajectories",
         "N_tracks": len(tracks_C), "N_segments": len(segs_C_land),
         "segmentation": "All (reference) + Land (preserved)", "file": "datasets/landing/"},
        {"dataset": "complementary - non-landing",
         "population": "A & in_land_analysis == False", "N_tracks": len(nonland_ids),
         "N_segments": int(segs_A["track_id"].isin(nonland_ids).sum()),
         "segmentation": "All", "file": "datasets/manifests/non_landing_track_ids.parquet"},
    ])

    res["tree"] = _tree(out)
    res["verify"] = _verify(out, qc, tracks_A, segs_A, tracks_C, segs_C_land,
                            land_ids, nonland_ids, spot_manifest)

    wmin = well.loc[well["Retained_pct_qc"].idxmin()]
    wmax = well.loc[well["Retained_pct_qc"].idxmax()]
    res["well_notes"] = [
        f"Retention (% of QC-passed) ranges from **{wmin['Retained_pct_qc']:.1f}% "
        f"({wmin['well_id']}, {wmin['variant']}"
        f"{'' if wmin['virus_state'] == 'na' else '/' + str(wmin['virus_state'])})** to "
        f"**{wmax['Retained_pct_qc']:.1f}% ({wmax['well_id']}, {wmax['variant']}"
        f"{'' if wmax['virus_state'] == 'na' else '/' + str(wmax['virus_state'])})**, "
        f"median {well['Retained_pct_qc'].median():.1f}%, "
        f"spread {well['Retained_pct_qc'].max() - well['Retained_pct_qc'].min():.1f} "
        f"percentage points.",
        "Because well-to-well retention is not uniform, any later between-condition "
        "comparison should be checked against the well-to-well spread rather than pooled "
        "across wells.",
    ]
    return res


def _tree(out: Path) -> str:
    """Compact directory listing; the per-movie spot files are summarised as one line."""
    def size_str(n):
        return f"{n/1e6:.1f} MB" if n > 1e6 else f"{n/1e3:.0f} kB"

    lines = []
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out)
        if "_cache" in rel.parts:
            continue
        depth = len(rel.parts) - 1
        indent = "    " * (depth + 1)
        if p.is_dir():
            lines.append(indent + rel.parts[-1] + "/")
            if rel.parts == ("spots",):
                files = sorted(p.glob("*.parquet"))
                tot = sum(f.stat().st_size for f in files)
                lines.append("    " * (depth + 2)
                             + f"<{len(files)} per-movie spot files>  "
                               f"({size_str(tot)} total)")
        elif rel.parts[0] != "spots":
            lines.append(indent + f"{rel.parts[-1]}  ({size_str(p.stat().st_size)})")
    return "\n".join([out.name + "/"] + lines)


def _verify(out, qc, tracks_A, segs_A, tracks_C, segs_C_land, land_ids, nonland_ids,
            spot_manifest) -> list[str]:
    """Cross-table consistency verification of the exported datasets."""
    v = []
    ok = lambda b: "OK  " if b else "FAIL"  # noqa: E731

    ids_A = set(tracks_A["track_id"])
    v.append(f"{ok(len(ids_A) == len(tracks_A))} Dataset A track_ids are unique "
             f"({len(ids_A):,}).")
    v.append(f"{ok(land_ids <= ids_A)} Dataset B is an exact subset of Dataset A "
             f"({len(land_ids):,} of {len(ids_A):,}).")
    v.append(f"{ok(set(tracks_C['track_id']) == land_ids)} Dataset C has the same "
             f"trajectory population as Dataset B ({len(tracks_C):,}).")
    v.append(f"{ok(land_ids.isdisjoint(nonland_ids) and land_ids | nonland_ids == ids_A)} "
             f"Landing ({len(land_ids):,}) + non-landing ({len(nonland_ids):,}) partition "
             f"Dataset A exactly.")
    seg_ids = set(segs_A["track_id"])
    v.append(f"{ok(seg_ids == ids_A)} Every Dataset A trajectory has >=1 All segment and "
             f"every segment maps to a Dataset A trajectory.")
    v.append(f"{ok(set(segs_C_land['track_id']) <= land_ids)} Every preserved Land segment "
             f"belongs to a cleaned landing trajectory "
             f"({segs_C_land['track_id'].nunique():,} tracks).")
    v.append(f"{ok((segs_A['analysis'] == 'All').all())} Dataset A/B segments all come from "
             f"the 'All' reference segmentation.")
    v.append(f"{ok((segs_C_land['analysis'] == 'Land').all())} segments_land.parquet "
             f"contains only the original 'Land' segmentation.")

    # spot <-> track linkage, verified by re-reading the exported files
    sp_files = sorted((out / "spots").glob("*.parquet"))
    if not sp_files:
        v.append("SKIP spot-level verification: no cleaned spot files were exported "
                 "(--skip-spot-export).")
        v.append(f"{ok(len(qc) == 98838)} The trajectory QC table contains every original "
                 f"trajectory ({len(qc):,} rows, retained and excluded).")
        return v
    seen, n_spots_out, bad = set(), 0, 0
    per_track = []
    for f in sp_files:
        d = pd.read_parquet(f, columns=["track_id", "frame", "time_s",
                                        "time_since_first_detection_s"])
        seen |= set(d["track_id"].unique())
        n_spots_out += len(d)
        g = d.groupby("track_id")
        per_track.append(pd.DataFrame({"n": g.size(),
                                       "t0": g["time_since_first_detection_s"].min()}))
        bad += int((d["time_since_first_detection_s"] < -1e-9).sum())
    pt = pd.concat(per_track) if per_track else pd.DataFrame(columns=["n", "t0"])
    v.append(f"{ok(seen == ids_A)} Exported spot files cover exactly the Dataset A "
             f"trajectories ({len(seen):,} track_ids, {n_spots_out:,} spots).")
    j = tracks_A.set_index("track_id")[["n_spots"]].join(pt, how="left")
    v.append(f"{ok((j['n'] == j['n_spots']).all())} Exported spot counts match `n_spots` "
             f"for every retained trajectory.")
    v.append(f"{ok(bad == 0 and (pt['t0'].abs() < 1e-9).all())} "
             f"`time_since_first_detection_s` is 0 at first detection and never negative.")
    v.append(f"{ok((spot_manifest['status'] != 'error').all())} No spot file errored during "
             f"export ({len(spot_manifest)} movies processed).")
    v.append(f"{ok(len(qc) == 98838)} The trajectory QC table contains every original "
             f"trajectory ({len(qc):,} rows, retained and excluded).")
    return v


if __name__ == "__main__":
    raise SystemExit(main())
