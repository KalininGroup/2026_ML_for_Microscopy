#!/usr/bin/env python
"""Entry point for Challenge 1.14 — Evaluating Measurement Preservation in Undersampled
AFM Force-Curve Reconstruction.

Examples:
    python run.py --all                 # grouped experimental evaluation + all figures/tables
    python run.py --figures-only        # regenerate figures from results/raw tables and curves
    python run.py --describe            # print calibrated metadata of available NHF files
    python run.py --curve-demo ...      # inspect one held-out curve (see --help)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CONFIG = ROOT / "configs" / "experiment.json"
DEFAULT_DATA = ROOT.parent / "datasets" / "1.14"
DEFAULT_RESULTS = ROOT / "results"


def load_config(path: str | Path, data_dir: str | Path | None = None) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if data_dir is not None:
        config["data_dir"] = str(data_dir)
    return config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="run experimental evaluation and generate figures")
    ap.add_argument("--figures-only", action="store_true", help="regenerate figures from existing results")
    ap.add_argument("--describe", action="store_true", help="describe available NHF files and exit")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    ap.add_argument("--no-resume", action="store_true", help="ignore cached per-file evaluation results")
    ap.add_argument("--demo-curve", action="store_true", help="print a simple reconstruction demo for one held-out curve")
    ap.add_argument("--file-id", default="F01")
    ap.add_argument("--scan", default="Forward")
    ap.add_argument("--pixel", type=int, default=1000)
    args = ap.parse_args(argv)

    config = load_config(args.config, args.data_dir)
    data_dir = Path(config.get("data_dir", DEFAULT_DATA))
    out_dir = Path(args.out_dir)

    if args.describe:
        from force_recon.data import describe_file, discover_files
        files = discover_files(data_dir, ROOT.parent / "execution-tracking")
        for i, p in enumerate(files):
            info = describe_file(p, f"F{i+1:02d}")
            print(json.dumps(info.to_dict(), indent=1))
        print(f"{len(files)} complete NHF files found in {data_dir}")
        return 0

    if args.demo_curve:
        from force_recon.demo import run_demo_curve
        run_demo_curve(config, data_dir, file_id=args.file_id, scan=args.scan, pixel=args.pixel)
        return 0

    if args.all:
        from force_recon.pipeline import run_evaluation
        result = run_evaluation(config, out_dir, data_dir, resume=not args.no_resume)
        from force_recon.figures import generate_all_figures
        generate_all_figures(ROOT, out_dir, result)
        return 0

    if args.figures_only:
        from force_recon.figures import generate_all_figures_from_disk
        generate_all_figures_from_disk(ROOT, out_dir)
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
