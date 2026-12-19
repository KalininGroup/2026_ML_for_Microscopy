"""Unlabeled: rank segmentations without ground truth (challenge 1.8).

Usage:
    python main.py rank     [FOLDER]   rank every dataset found in FOLDER
    python main.py evaluate [FOLDER]   true Dice and object F1 of the volumes with ground truth
    python main.py validate [FOLDER]   all validation tests (run 'evaluate' first)
    python main.py look     [FOLDER]   middle slices with candidate outlines
    python main.py maps     [FOLDER]   spatial maps of likely errors + review priority (after 'rank')
    python main.py check    [FOLDER]   final check of every ranking CSV
    python main.py train    [FOLDER]   rebuild data/training/*.csv

FOLDER defaults to data/raw. Results go to results/ (change with -o).
Add --only vesicles | placenta | lamellae to run one dataset. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from unlabeled.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
