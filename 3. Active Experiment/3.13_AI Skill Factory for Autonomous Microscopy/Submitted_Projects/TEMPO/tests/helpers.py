"""Shared test fixtures. Anything built here is SYNTHETIC unless it reads experiments/ (genuine records)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REC = ROOT / "experiments" / "refined_factory" / "records"
# a genuine model-written kernel recorded in the Refined run (passes the 245-case oracle)
GOOD_EUC = (REC / "full-01" / "eucentric_height" / "1" / "kernel.txt").read_text()
GOOD_EUC_RENAMED = GOOD_EUC.replace("length", "L").replace("correction", "corr")      # equivalent up to renaming
GOOD_EUC_VARIANT = GOOD_EUC.replace("230", "250")                                      # still passes the oracle, NOT equivalent
BAD_SYNTAX = "def choose(xs, ys):\n    return (xs[0] +"
BAD_IMPORT = "import os\ndef choose(xs, ys):\n    return 0\n"


def passing_runs(seeds, seconds=5.0):
    return [dict(seed=s, ok=True, seconds=seconds, error=None, start_um=10.0, end_um=0.01) for s in seeds]


def failing_runs(seeds, seconds=5.0, error="ValueError('No reliable initial parallax')"):
    return [dict(seed=s, ok=False, seconds=seconds, error=error, start_um=0.54, end_um=0.54) for s in seeds]


def synthetic_behaviour(task, source, seeds):
    """SYNTHETIC grader: 250-variant is faster, 230 original is slower, anything else fails."""
    if "250" in source:
        return passing_runs(seeds, 4.0)
    if "230" in source:
        return passing_runs(seeds, 6.0)
    return failing_runs(seeds)
