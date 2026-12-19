#!/usr/bin/env python
"""Command-line entry point for the Challenge 2.10 thermal-drift digital twin.

Examples
--------
Full reproducible pipeline (nominal + held-out + sweeps + validation + figures):
    python run.py --all

One independent model/programme pair (programme and model config kept separate):
    python run.py --model-config configs/model.json \\
                  --programme configs/programmes/heldout.json \\
                  --scan-config configs/scan_heldout.json \\
                  --out-dir results/heldout_single --label heldout

A scan-free run (thermal states, sensors, displacement only):
    python run.py --model-config configs/model.json \\
                  --programme configs/programmes/nominal.json \\
                  --out-dir results/nominal_scanfree
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal_drift.runner import run_all, run_single  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description=(
            "Digital twin of time-dependent thermal drift and raster-scan distortion in AFM "
            "(Challenge 2.10, team MTC). Synthetic illustrative model; no experimental calibration."
        ),
    )
    p.add_argument("--all", action="store_true", help="Run nominal, held-out, sweeps, validation and generate all figures.")
    p.add_argument("--model-config", type=str, default=None, help="Path to thermal/mechanical/sensor model JSON.")
    p.add_argument("--programme", type=str, default=None, help="Path to a heating-programme JSON (separate from the model).")
    p.add_argument("--scan-config", type=str, default=None, help="Optional path to raster-scan/reference-surface JSON.")
    p.add_argument("--scan-start-s", type=float, default=None, help="Optional override of scan start time (s).")
    p.add_argument("--time-step-s", type=float, default=None, help="Optional output time step for tables (s).")
    p.add_argument("--label", type=str, default=None, help="Label/tag for single-run output files.")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for tables/JSON (default: results/ for --all, results/single for single run).")
    p.add_argument("--fig-dir", type=str, default=None, help="Figure directory (default: figures/ for --all, figures/single_run for single run with --plot).")
    p.add_argument("--plot", action="store_true", help="In single-run mode, also generate a single-run overview figure in all four formats.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all:
        if args.model_config or args.programme:
            parser.error("Use either --all or --model-config/--programme, not both.")
        out_dir = Path(args.out_dir) if args.out_dir else None
        fig_dir = Path(args.fig_dir) if args.fig_dir else None
        result = run_all(
            project_dir=ROOT, out_dir=out_dir, fig_dir=fig_dir, make_figures=True,
            command="python " + " ".join(sys.argv),
        )
        nom, ho = result["nominal"], result["heldout"]
        nd, hd = nom.summary["drift"], ho.summary["drift"]
        print("Challenge 2.10 digital twin - full pipeline complete")
        print(f"Nominal: peak |dx|={nd['dx_peak_abs_um']:.4f} um, |dy|={nd['dy_peak_abs_um']:.4f} um, |dz|={nd['dz_peak_abs_nm']:.2f} nm; "
              f"hold dz {nd['dz_hold_start_nm']:.2f}->{nd['dz_hold_end_nm']:.2f} nm")
        print(f"Held-out: peak |dx|={hd['dx_peak_abs_um']:.4f} um, |dy|={hd['dy_peak_abs_um']:.4f} um, |dz|={hd['dz_peak_abs_nm']:.2f} nm")
        print(f"Validation all pass: {result['validation']['all_pass']}")
        if result.get("figure_report") is not None:
            print(f"Figure export checks pass: {result['figure_report']['all_pass']} ({result['figure_report']['n_files']} files)")
        print(f"Results: {out_dir or (ROOT / 'results')}")
        print(f"Figures: {fig_dir or (ROOT / 'figures')}")
        return 0
    if not args.model_config or not args.programme:
        parser.print_help()
        print("\nERROR: choose --all or provide both --model-config and --programme.", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "results" / "single")
    fig_dir = Path(args.fig_dir) if args.fig_dir else None
    if args.label:
        label = args.label
    else:
        import json

        with open(args.programme, "r", encoding="utf-8") as fh:
            label = json.load(fh).get("name", Path(args.programme).stem)
    res = run_single(
        args.model_config, args.programme, args.scan_config, out_dir=out_dir, fig_dir=fig_dir,
        scan_start_s=args.scan_start_s, time_step_s=args.time_step_s, label=label, make_plot=args.plot,
    )
    d = res.summary["drift"]
    print(f"Single run complete: {res.label}")
    print(f"Programme: {res.programme.name} | model: {args.model_config}")
    print(f"Peak |dx|={d['dx_peak_abs_um']:.4f} um, |dy|={d['dy_peak_abs_um']:.4f} um, |dz|={d['dz_peak_abs_nm']:.2f} nm")
    print(f"Hold dz change: {d['dz_change_during_hold_nm']:.2f} nm; dz rate at hold+20 s: {d['dz_rate_hold_start_plus_20s_nm_per_s']:.3f} nm/s")
    if res.scan is not None:
        print(f"Scan image RMSE: {res.scan.metrics['image_rmse_nm']:.2f} nm; mean bias: {res.scan.metrics['image_mean_bias_nm']:.2f} nm")
    print(f"Outputs written to: {out_dir}")
    if args.plot:
        print(f"Overview figure written to: {fig_dir or (ROOT / 'figures' / 'single_run')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
