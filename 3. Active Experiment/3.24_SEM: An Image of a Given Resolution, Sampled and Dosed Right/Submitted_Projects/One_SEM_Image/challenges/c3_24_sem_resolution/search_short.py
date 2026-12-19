"""The stronger rival: the sharpness search of simple.py with fewer images and shorter exposures, with our settings, behind the same entry point. Give this file to the organisers' evaluate.py as --solution."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlm3.sem import grab  # noqa: E402
from simple import METHODS  # noqa: E402


def solve_s1(session):
    return METHODS["short"](session.twin, session.task, grab).run()
