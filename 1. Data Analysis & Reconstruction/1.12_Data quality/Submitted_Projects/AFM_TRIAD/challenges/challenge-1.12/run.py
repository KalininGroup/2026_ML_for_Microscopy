#!/usr/bin/env python
"""Command-line entry point for Challenge 1.12 AFM image-quality assessment.

Project: Distinguishing Genuine Surface Features from Noise and Artifacts in
Atomic Force Microscopy (Microscopy Hackathon 3, team MTC).

Examples
--------
Score one NHF file::

    python run.py --image G:\\michack-afm\\datasets\\1.12\\Albert_A_1.nhf

Regenerate every result table and figure from the 40 real NHF scans::

    python run.py --all

Use a custom results directory (figures still go to ``figures/``)::

    python run.py --all --out-dir results_repro

Recompute cohort-median calibration constants only::

    python run.py --calibrate

Regenerate figures from existing results (no NHF scoring)::

    python run.py --figures-only
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from afm_quality import (  # noqa: E402
    assess_image,
    calibrate_from_features,
    explain_score,
    load_calibration,
    load_corruption_config,
    load_scoring_config,
    resolve_data_dir,
)
from afm_quality.config import CONFIG_DIR, list_nhf_files, save_json  # noqa: E402


def _default_results_dir() -> pathlib.Path:
    return ROOT / "results"


def _default_figures_dir() -> pathlib.Path:
    return ROOT / "figures"


def cmd_image(args: argparse.Namespace) -> int:
    cfg = load_scoring_config(args.scoring_config)
    cal = load_calibration(args.calibration, required=True)
    res = assess_image(args.image, config=cfg, calibration=cal)
    if args.json:
        print(json.dumps(res, indent=2, default=lambda o: float(o) if hasattr(o, "item") else str(o)))
    else:
        meta = res.get("meta", {})
        if meta.get("file"):
            print(f"File: {meta['file']}  |  shape: {meta.get('shape')}  |  unit: {meta.get('raw_unit')} -> nm")
        print(explain_score(res))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from afm_quality.evaluation import calibrate_cohort

    data_dir = resolve_data_dir(args.data_dir)
    cfg = load_scoring_config(args.scoring_config)
    out = pathlib.Path(args.calibration) if args.calibration else CONFIG_DIR / "calibration.json"
    cal = calibrate_cohort(data_dir, cfg, out, log=print)
    print("Calibration saved to", out)
    print({k: cal[k] for k in ("d50_mid_nm", "d50_coarse_nm", "noise50_nm", "row50_nm", "col50_nm", "ncc50", "p_ncc")})
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    from afm_quality.evaluation import calibrate_cohort, evaluate_corruptions

    t0 = time.time()
    results_dir = pathlib.Path(args.out_dir) if args.out_dir else _default_results_dir()
    figures_dir = pathlib.Path(args.figures_dir) if args.figures_dir else _default_figures_dir()
    results_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(args.data_dir)
    cfg = load_scoring_config(args.scoring_config)
    corr_cfg = load_corruption_config(args.corruption_config)
    print(f"[run] data_dir={data_dir}  results_dir={results_dir}  figures_dir={figures_dir}")
    cal_path = pathlib.Path(args.calibration) if args.calibration else CONFIG_DIR / "calibration.json"
    if args.calibrate or not cal_path.exists():
        print("[run] computing cohort-median calibration from the 40 real scans ...")
        calibrate_cohort(data_dir, cfg, cal_path, log=print)
    cal = load_calibration(cal_path, required=True)
    print("[run] calibration:", {k: round(cal[k], 6) for k in ("d50_mid_nm", "d50_coarse_nm", "noise50_nm",
                                                               "row50_nm", "col50_nm", "ncc50", "p_ncc")})
    families = None
    ev = evaluate_corruptions(data_dir=data_dir, cfg=cfg, cal=cal, corr_cfg=corr_cfg,
                              out_dir=results_dir, families=families, max_files=args.quick,
                              save=True, log=print)
    print(f"[run] evaluation done in {time.time() - t0:.0f}s: real={len(ev['real'])} rows, "
          f"corruption runs={len(ev['corruptions'])} rows")
    if not args.skip_figures:
        from afm_quality.figures import make_all_figures
        fv = make_all_figures(results_dir, figures_dir, data_dir=data_dir, cfg=cfg, cal=cal,
                              corr_cfg=corr_cfg, log=print)
        val = fv["validation"]
        print(f"[run] figure validation: status={val['status']} exports={sum(1 for v in fv['verification'].values() if v['passed'])}/{len(fv['verification'])} "
              f"checks={val['n_pass']}/{val['n_checks']}")
        if val["status"] == "FAIL":
            print("[run] WARNING: figure validation reported FAIL; inspect figures/FIGURE-VALIDATION-REPORT.md")
    print(f"[run] ALL DONE in {time.time() - t0:.0f}s")
    return 0


def cmd_figures_only(args: argparse.Namespace) -> int:
    from afm_quality.figures import make_all_figures

    results_dir = pathlib.Path(args.out_dir) if args.out_dir else _default_results_dir()
    figures_dir = pathlib.Path(args.figures_dir) if args.figures_dir else _default_figures_dir()
    data_dir = resolve_data_dir(args.data_dir) if args.data_dir else None
    if data_dir is None:
        try:
            data_dir = resolve_data_dir(None)
        except FileNotFoundError:
            data_dir = None
    cfg = load_scoring_config(args.scoring_config)
    cal = load_calibration(args.calibration, required=True)
    corr_cfg = load_corruption_config(args.corruption_config)
    fv = make_all_figures(results_dir, figures_dir, data_dir=data_dir, cfg=cfg, cal=cal,
                          corr_cfg=corr_cfg, log=print)
    print(f"[figures] validation status={fv['validation']['status']} "
          f"({fv['validation']['n_pass']}/{fv['validation']['n_checks']} numerical checks)")
    return 0


def cmd_validate_figures(args: argparse.Namespace) -> int:
    from afm_quality.figures import refresh_validation_report

    results_dir = pathlib.Path(args.out_dir) if args.out_dir else _default_results_dir()
    figures_dir = pathlib.Path(args.figures_dir) if args.figures_dir else _default_figures_dir()
    if not (figures_dir / "FIGURE-MANIFEST.csv").exists():
        print("No FIGURE-MANIFEST.csv; run --figures-only or --all first.")
        return 1
    val = refresh_validation_report(results_dir, figures_dir, log=print)
    for c in val["checks"]:
        if not c["passed"]:
            print("  FAIL:", c)
    return 0 if val["status"] in ("PASS", "PASS_WITH_PENDING_VISUAL") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AFM image-quality assessment (Challenge 1.12, team MTC)")
    p.add_argument("--all", action="store_true", help="run full cohort + corruption evaluation and regenerate all figures")
    p.add_argument("--image", type=str, default=None, help="score a single .nhf file")
    p.add_argument("--json", action="store_true", help="with --image: print full JSON result")
    p.add_argument("--calibrate", action="store_true", help="recompute cohort-median calibration constants from real scans")
    p.add_argument("--figures-only", action="store_true", help="regenerate figures/manifest/validation from existing results")
    p.add_argument("--validate-figures", action="store_true", help="re-verify exported figures and numerical consistency")
    p.add_argument("--out-dir", type=str, default=None, help="results directory (default: <project>/results)")
    p.add_argument("--figures-dir", type=str, default=None, help="figures directory (default: <project>/figures)")
    p.add_argument("--data-dir", type=str, default=None, help="directory containing the 40 real NHF files (read-only)")
    p.add_argument("--scoring-config", type=str, default=None, help="path to scoring JSON (default: configs/scoring.json)")
    p.add_argument("--calibration", type=str, default=None, help="path to calibration JSON (default: configs/calibration.json)")
    p.add_argument("--corruption-config", type=str, default=None, help="path to corruptions JSON (default: configs/corruptions.json)")
    p.add_argument("--skip-figures", action="store_true", help="with --all: skip figure generation")
    p.add_argument("--quick", type=int, default=None, help="with --all: assess only N evenly spaced scans (development only)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.image:
        return cmd_image(args)
    if args.calibrate and not args.all:
        return cmd_calibrate(args)
    if args.all:
        return cmd_all(args)
    if args.figures_only:
        return cmd_figures_only(args)
    if args.validate_figures:
        return cmd_validate_figures(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
