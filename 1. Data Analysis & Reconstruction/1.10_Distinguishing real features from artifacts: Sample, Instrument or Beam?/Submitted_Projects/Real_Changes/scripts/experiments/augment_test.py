"""Make an honest mixed test set: augmented copies of the untouched practice seeds 21-24 (3 copies each), so some
copies carry both an instrument fault and beam damage. Reuses augment.py unchanged; only adds a preset.

    uv run python -m scripts.experiments.augment_test SOURCE_SERIES_FOLDER     writes data/augmented-test/
    uv run python -m scripts.measure data/augmented-test reports/augmented-test-evidence.json
"""
import sys
from pathlib import Path

from scripts.experiments import augment

augment.PRESETS["test"] = (range(21, 25), 3)

if __name__ == "__main__":
    augment.main(Path(sys.argv[1]), "test")
