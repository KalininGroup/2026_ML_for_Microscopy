"""Numbers of the README that are computed from the saved counts (needs only numpy): python summary_of_counts.py > results/summary_of_counts.txt

Interval: the nine misalignments 112-120 are drawn again with replacement (each brings its five conditions with it), 20,000 times; middle 95 %."""
import math
from pathlib import Path

import numpy as np

from independent_test import RANGE, phase

HERE = Path(__file__).resolve().parent; CASES = range(112, 121); u = np.linspace(-.03, .03, 121); ty, tx = np.meshgrid(u, u, indexing="ij"); R = np.hypot(tx, ty)
err = lambda p, r=.03: np.abs(phase(p, tx, ty)[R <= r + 1e-9]).max() / (math.pi / 4)


def read(name):
    """(condition, case) -> aligned, error, unexplained share"""
    rows = [l.split("|") for l in open(HERE / "results" / name) if l.startswith("COUNT|")]
    return {(q[1], int(q[2])): (int(q[4]), float(q[3]), float(q[5])) for q in rows}


new, old = read("count_new_cases.txt"), read("count_new_cases_previous_version.txt"); conds = list(dict.fromkeys(k for k, _ in new))
a, b = (np.array([sum(d[k, c][0] for k in conds) for c in CASES]) for d in (new, old)); draw = np.random.default_rng(0).integers(0, len(a), (20000, len(a)))
for name, x in (("final version", a), ("previous version", b), ("difference", a - b)):
    lo, hi = np.percentile(x[draw].sum(1) / len(a) / 5 * 100, [2.5, 97.5]); print(f"{name}: {x.sum()} of 45 = {x.sum() / .45:.0f} %, 95 % interval {lo:.0f} to {hi:.0f}; per misalignment {x.tolist()}")
for k in conds:
    w = sum(new[k, c][0] > old[k, c][0] for c in CASES); l = sum(new[k, c][0] < old[k, c][0] for c in CASES)
    print(f"{k}: final {sum(new[k, c][0] for c in CASES)}, previous {sum(old[k, c][0] for c in CASES)}, gained {w}, lost {l}; unexplained share, aligned {sorted(new[k, c][2] for c in CASES if new[k, c][0])}, missed {[(new[k, c][2], 'error %.2f' % new[k, c][1]) for c in CASES if not new[k, c][0]]}")
s = [err((np.random.default_rng(5000 + c).random(10) * 2 - 1) * RANGE + 1.5 * np.eye(10)[0]) for c in CASES]; print(f"error at the start, cases 112-120: {min(s):.0f} to {max(s):.0f} times the limit")
print("largest hidden value of each aberration, phase at 10 and at 30 mrad, in units of the limit (pi/4):")
for j, name in ((2, "A1"), (4, "B2"), (0, "C1"), (6, "A2"), (1, "C3"), (8, "A3")): v = RANGE[j] * np.eye(10)[j]; print(f"  {name}: {err(v, .01):.1f}  {err(v):.0f}")
