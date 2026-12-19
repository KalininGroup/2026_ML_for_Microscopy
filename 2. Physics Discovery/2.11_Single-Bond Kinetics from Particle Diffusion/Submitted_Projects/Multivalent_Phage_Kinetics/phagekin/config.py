"""Project-wide paths and constants. All paths are relative to the project root so the
pipeline is portable (no hard-coded drive letters)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "public"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"

SPLITS = ("examples_bonds", "examples_kinetics", "data", "test")

# Relative tolerance used to call an inter-observation interval "nominal".
DT_RTOL = 1e-3

# Categorical palette (fixed order, never cycled) - validated reference instance.
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
