"""Expected points of a scored run, with our own copy of the server's rule, from the saved practice and sandbox results.

    python estimate.py                  reads outputs/3.2/results.jsonl and outputs/3.3/check.jsonl

3.2: the server graded the practice answers, so the success rate is measured.
3.3: no grades exist. The chance is computed from the spread we measured and from SYSTEMATIC, our own guess of the
     error that repetition cannot show (where the edge is placed). The result is only as good as that guess.
"""
import json
import statistics as st
import sys
from collections import defaultdict
from math import exp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c3_03_sem_metrology"))

# rows that were run with the final code of each task, on samples never used to write it
TAGS = {"hunt-track-crack": "night2", "hunt-gap-particle": "night2", "hunt-pad-crack": "final2", "hunt-cone-angle": ("final6", "review1")}
CHECK_TAGS = ("test4", "test5", "test6", "test7", "review1", "review3")
SERVER_SHARE = .62          # the server's clock against ours: it does not count its own work (measured in practice)
# relative error that repeated runs do not show, 1 sigma, our judgement
SYSTEMATIC = {"um-mems-width": .008, "um-mems-gap": .012, "um-mems-pitch": .002, "um-tilt-height": .012, "um-asic-pad": .006,
              "um-asic-m1-width": .020, "um-asic-m2-width": .015, "um-asic-m3-width": .012, "um-asic-m4-width": .010,
              "um-lens-diameter": .003, "um-lens-period": .002, "um-lens-pillar-diameter": .035, "um-pic-grating-pitch": .002,
              "um-pic-grating-duty": .012, "um-pic-spiral-pitch": .010, "um-pic-cladding": .045}


def score(q, t, t_ref, alarms=0, attempt=1):
    """The server's default formula for an accepted answer (no dose term in these tasks)."""
    return max(0., 1000 * q * exp(-t / t_ref) - 50 * alarms - 100 * (attempt - 1))


def quality(err, tol):
    return np.where(err < tol, 1 - .5 * err / tol, 0.)


def blind(values, tol):
    """Baseline without a microscope: answer the typical value of the other specimens, after 5 s."""
    v = np.array(values)
    if len(v) < 4:
        return float("nan")
    return float(np.mean([quality(abs(np.median(np.delete(v, i)) / v[i] - 1), tol) for i in range(len(v))]))


def hunt():
    R, V = defaultdict(list), defaultdict(list)
    for line in open(ROOT / "outputs/3.2/results.jsonl"):
        r = json.loads(line)
        if r["tag"] in np.atleast_1d(TAGS.get(r["task"], "final1")):
            R[r["task"]].append(r)
        if r["correct"] and "value" in r.get("answer", {}) and not r.get("probe"):
            V[r["task"]].append(r["answer"]["value"])
    tol = {"hunt-particle-size": .04, "hunt-patch-unetched": .03, "hunt-cone-angle": .1}
    total = 0
    print("| Task | Right | Time [s] | If right | Expected | Typical value, no microscope |\n|---|---|---|---|---|---|")
    for k, rows in R.items():
        n, ok = len(rows), sum(r["correct"] for r in rows)
        t = st.mean(r["server"]["time_used"] for r in rows if r.get("server"))
        p = (ok + 1) / (n + 2)                       # few samples: 5 of 5 counts as 86 %, not 100 %
        e = p * score(.85, t, 900)
        total += e
        b = score(1, 5, 900) * blind(V[k], tol[k]) if k in tol else 0.
        print(f"| {k} | {ok} of {n} | {t:.0f} | {score(.5, t, 900):.0f}-{score(1, t, 900):.0f} | {e:.0f} | {b:.0f} |")
    print(f"sum {total:.0f} of 9000\n")


def metro():
    from check import TOL, results
    V, W = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for r in results(CHECK_TAGS):
        for k, v in r.get("values", {}).items():
            V[k][r["seed"]].append(v)
            W[k].append(r["wall"])
    rng, total = np.random.default_rng(0), 0
    print("| Task | Allowed | Same sample, two starts | Values on new samples | Time [s] | Chance | Expected | Typical value |\n"
          "|---|---|---|---|---|---|---|---|")
    for k, tol in TOL.items():
        tol /= 100
        rep = [max(v) / min(v) - 1 for v in V[k].values() if len(v) > 1]
        s = float(np.hypot(SYSTEMATIC[k], (np.mean(rep) if rep else .01) / 1.13))
        q = quality(abs(rng.normal(0, s, 100000)), tol)
        t = SERVER_SHARE * np.mean(W[k])
        e = score(1, t, 500) * q.mean() * .9         # .9: one gross failure in ten, not excluded by so few samples
        total += e
        one = [np.mean(v) for v in V[k].values()]
        print(f"| {k} | {100 * tol:g} % | {', '.join(f'{100 * x:.2f} %' for x in rep)} | {', '.join(f'{x:.4g}' for x in one)} | "
              f"{t:.0f} | {90 * (q > 0).mean():.0f} % | {e:.0f} | {score(1, 5, 500) * blind(one, tol):.0f} |")
    print(f"sum {total:.0f} of 16000")
    return total


if __name__ == "__main__":
    hunt()
    metro()
    edge = {k for k in SYSTEMATIC if "width" in k or k in ("um-mems-gap", "um-tilt-height", "um-pic-grating-duty", "um-lens-pillar-diameter")}
    SYSTEMATIC.update({k: 2 * SYSTEMATIC[k] for k in edge})
    print("\nThe same with twice the guessed error wherever an edge must be placed:")
    metro()
