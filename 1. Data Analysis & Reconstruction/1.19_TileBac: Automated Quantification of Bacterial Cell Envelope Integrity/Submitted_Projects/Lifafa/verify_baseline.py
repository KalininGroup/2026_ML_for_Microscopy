"""Compare all baseline rows against the supplied reference tables."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
for stem in ("11_boundary_continuity", "11_boundary_continuity_per_instance"):
    filename = stem + ".csv"
    reference = pd.read_csv(root / "results" / filename)
    replay = pd.read_csv(root / ".baseline" / "outputs" / filename)
    pd.testing.assert_frame_equal(reference, replay, check_exact=True)
    print(filename, len(reference), "matching rows")
