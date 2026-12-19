"""Which side is called a? Rule read on TRAINING crystals that are not in validation: when a and b differ, a lies along the image columns or not.
python order.py TAG : effect on the validation answers."""
import json, sys
import numpy as np
from solve import ROOT, split, score, Image, lat2
D = json.load(open(ROOT / f"outputs/2.08/solve_val{sys.argv[1]}.json")); tr, va = split(); V = {d["id"]: d for d in va}


def along(L):
    """For each of the two sides: angle to the column direction (0-90 degrees), L rows = (row, column) components."""
    return np.degrees(np.arctan2(abs(L[:, 0]), abs(L[:, 1])))


if __name__ == "__main__":
    n = flips = good = bad = 0; err0, err1 = [], []; rows = []
    for i, p, e, t, s in D:
        if p is None: continue
        d = V[i]; L = np.array(p["L"]); la, lb = p["abc"][:2]; g = p["gam"]; w = along(L); a, b = d["abc"][:2]; err0.append(abs(la - a)); q = la
        if abs(la - lb) > .05:
            right = abs(la - a) + abs(lb - b) <= abs(lb - a) + abs(la - b); n += 1; rows.append((abs(g - 90) < 3, abs(a - b) > .05, right, w[0] < w[1], w.round(0).tolist(), round(la, 2), round(lb, 2), d["formula"]))
        err1.append(q)
    R = np.array([r[:4] for r in rows])
    for rect in (True, False):
        k = R[:, 0] == rect; print("rectangular" if rect else "oblique", "answers with a != b:", k.sum(), "| order right now", R[k, 2].mean().round(3), "| a nearer the columns, as answered", R[k, 3].mean().round(3), "| rule 'a nearer columns' right", (R[k, 2] == R[k, 3]).mean().round(3), "| the two agree and wrong", (~R[k, 2] & R[k, 3]).sum(), "disagree: answer right", (R[k, 2] & ~R[k, 3]).sum(), "rule right", (~R[k, 2] & ~R[k, 3]).sum())
    print("wrong now:"); [print(r) for r in rows if not r[2]]
