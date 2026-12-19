"""Challenge 3.24, the function that the organisers call: solve_s1(session) acquires the image of session.task. The last grabbed frame is the delivered image.

Rules: sem_resolution_dose/README.md of MLM3_Challenges, "Final evaluation". Used: images, SmartSEM controls including the two centrings (allowed there),
and, if BEAM in solver.py says so, the beam angle of the instrument model (AP_TWIN_ALPHA, allowed there). Not used: truth, TwinProbe, automatic functions.
All fixed numbers are in solver.py: no trained weights, no download, no GPU.
    python sem_resolution_dose/evaluate.py --solution .../solution.py --task S1-a --seeds 3 7 12 --stage-errors --fresh-twin"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlm3.sem import grab  # noqa: E402
from solver import Solver  # noqa: E402

# what an earlier user of the same microscope may have left: (name, value as read, value to set)
KNOWN = (("DP_DETECTOR_TYPE", "InLens", "InLens"), ("DP_HIGH_CURRENT", "Off", 0), ("DP_SCAN_ROT", "Off", 0), ("AP_BRIGHTNESS", 50.0, 50.0), ("AP_CONTRAST", 50.0, 50.0))


def solve_s1(session):
    twin = session.twin
    for name, read, value in KNOWN:
        code, now = twin.Get(name)
        if code == 0 and now != read: twin.Set(name, value)              # option B has no brightness and contrast
    return Solver(twin, session.task, grab).run()
