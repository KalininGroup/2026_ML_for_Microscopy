"""Regenerate all scientific figures, manifest and validation report from saved source data.

Run from the project root:
    python scripts/generate_figures.py

Reads plot-ready CSV/JSON from results/figure_data and writes PNG/TIFF (600 dpi),
PDF and SVG to figures/.  Does not rerun simulations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal_drift.plotting import finalize_figures, generate_all_figures  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Regenerate figures from results/figure_data.")
    p.add_argument("--figure-data-dir", default=str(ROOT / "results" / "figure_data"))
    p.add_argument("--fig-dir", default=str(ROOT / "figures"))
    p.add_argument("--project-dir", default=str(ROOT))
    args = p.parse_args(argv)
    made = generate_all_figures(args.figure_data_dir, args.fig_dir, args.project_dir)
    report = finalize_figures(args.figure_data_dir, args.fig_dir, args.project_dir)
    print(f"Generated {len(made)} figures from {args.figure_data_dir}")
    print(f"Export validation pass: {report['all_pass']} ({report['n_files']} files)")
    if not report["all_pass"]:
        for fid, fv in report["figures"].items():
            if not fv["pass"]:
                print("FAILED:", fid)
        return 1
    print(f"Manifest: {Path(args.fig_dir) / 'FIGURE-MANIFEST.csv'}")
    print(f"Validation report: {Path(args.fig_dir) / 'FIGURE-VALIDATION-REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
