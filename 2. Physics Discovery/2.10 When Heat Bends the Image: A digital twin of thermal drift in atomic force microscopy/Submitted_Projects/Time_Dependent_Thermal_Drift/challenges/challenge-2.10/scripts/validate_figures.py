"""Validate already-exported figure files without regenerating them.

Run from the project root:
    python scripts/validate_figures.py
Writes figures/FIGURE-MANIFEST.csv, figures/FIGURE-VALIDATION-REPORT.md,
results/figure_validation.json and results/figure_previews/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal_drift.plotting import finalize_figures  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate exported figures (formats, DPI, vector text).")
    p.add_argument("--figure-data-dir", default=str(ROOT / "results" / "figure_data"))
    p.add_argument("--fig-dir", default=str(ROOT / "figures"))
    p.add_argument("--project-dir", default=str(ROOT))
    args = p.parse_args(argv)
    report = finalize_figures(args.figure_data_dir, args.fig_dir, args.project_dir)
    print(f"Figures checked: {report['n_figures']}; files: {report['n_files']}; PASS: {report['all_pass']}")
    for fid, fv in report["figures"].items():
        status = "PASS" if fv["pass"] else "FAIL"
        png = fv["files"]["png"]
        tif = fv["files"]["tiff"]
        pdf = fv["files"]["pdf"]
        svg = fv["files"]["svg"]
        print(f"  {status} {fid}: PNG {png.get('width_px')}x{png.get('height_px')} @ {png.get('dpi_x')} dpi | "
              f"TIFF @ {tif.get('dpi_x')} dpi, unit={tif.get('resolution_unit_tag')} | "
              f"PDF text={pdf.get('text_chars')} chars, images={pdf.get('embedded_images')} | "
              f"SVG text={svg.get('text_elements')}, images={svg.get('image_elements')}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
