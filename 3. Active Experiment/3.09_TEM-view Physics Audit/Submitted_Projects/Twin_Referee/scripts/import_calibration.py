"""Brings the 3.7 calibration results into the Referee Court page (its "Calibration (3.7)" tab).

    python scripts/import_calibration.py ../microscopy-challenge-3.7

Reads results/court.json of the 3.7 repository (made there by scripts/court_data.py) and writes docs/court/calib-data.js.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "microscopy-challenge-3.7").resolve()
    data = json.loads((src / "results" / "court.json").read_text())
    out = ROOT / "docs" / "court" / "calib-data.js"
    out.write_text("window.CALIB = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {out} from {src}")


if __name__ == "__main__":
    main()
