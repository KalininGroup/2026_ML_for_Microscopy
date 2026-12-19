from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent
WORK_DIR = ROOT / ".baseline"
OUTPUT_DIR = WORK_DIR / "outputs"
PREDICTION_DIR = WORK_DIR / "predictions"
os.environ.setdefault("MPLBACKEND", "Agg")
if not (WORK_DIR / "ready").exists():
    raise RuntimeError("Run python prepare_baseline.py PATH_TO_ARCHIVE first.")
OUTPUT_DIR.mkdir(exist_ok=True)
