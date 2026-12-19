"""Tables of the README for films that do not repeat. python count_thin_film.py > results/thin_film_table.txt   (needs only numpy)
First set = cases A 131-142 and B 151-160, second set = A 143-150 and B 161-168. Every result is one run of one case; "first count" of the first set comes from another type of graphics card; "both sets" uses the first count of every case.
Interval: the misalignments are drawn again 20,000 times, middle 95 %. p: exact sign test of the cases that change."""
from math import comb
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent / "results"; R, steps = {}, {}
NAME = {"dense": "32 images, one round, 32 different steps", "near": "32 images, one round, 16 steps and 16 more near focus", "repeat": "32 images, one round, 16 steps twice"}; OLD, TWO = "16 images, one round (previous version)", "32 images, two rounds of 16"
def put(v, f, c, s, e):
    if s == 1: R.setdefault(v, {})[f, c] = e
    else: steps.setdefault((s, v), {})[f, c] = e
for l in open(D / "count_second_round.txt"):
    if l.startswith("ROUND|"): q = l.split("|"); put(OLD + ", first count", q[1], int(q[2]), 1, float(q[4])); put(TWO + ", first count", q[1], int(q[2]), 1, float(q[6]))
for name in ("control_32_images.txt", "second_set.txt"):
    for l in open(D / name):
        if "|CONTROL|" in l:
            q = l.split("|"); v, f, c, s = q[2], q[3], int(q[4]), float(q[5])
            if v == "two": put(OLD, f, c, s, float(q[7]))
            put(TWO if v == "two" else NAME[v], f, c, s, float(q[9]))
        elif l.startswith("THIN|32|"): q = l.split("|"); put(NAME["dense"], q[2], int(q[3]), float(q[4]), float(q[6]))
for v in (OLD, TWO):      # first count of every case: the first set on one card, the second on the other
    if v in R: R[v + ", first count"].update({k: e for k, e in R[v].items() if k not in R[v + ", first count"]})
draw = lambda n: np.random.default_rng(0).integers(0, n, (20000, n))
def compare(a, b, K):
    x, y = (np.array([R[v][k] <= 1 for k in K], float) for v in (a, b)); d = x - y; w, l = int((d > 0).sum()), int((d < 0).sum()); m = w + l; p = min(1., 2 * sum(comb(m, j) for j in range(min(w, l) + 1)) / 2 ** m) if m else 1.
    lo, hi = np.percentile(d[draw(len(K))].mean(1) * 100, [2.5, 97.5]); return f"{100 * d.mean():+.0f} points ({lo:.0f} to {hi:.0f}), gained {w}, lost {l}, p = {p:.2g}"
SETS = {"first set": [("A", c) for c in range(131, 143)] + [("B", c) for c in range(151, 161)], "second set": [("A", c) for c in range(143, 151)] + [("B", c) for c in range(161, 169)]}; SETS["both sets"] = SETS["first set"] + SETS["second set"]
for s, K in SETS.items():
    print(f"== {s}, {len(K)} misalignments")
    for v, r in R.items():
        if (s == "both sets" and "first count" not in v) or (s == "second set" and "first count" in v): continue
        k = [x for x in K if x in r]
        if not k: continue
        e = np.array([r[x] for x in k]); ok = e <= 1; lo, hi = np.percentile(ok[draw(len(k))].mean(1) * 100, [2.5, 97.5]); print(f"{v}: {ok.sum()} of {len(k)} ({lo:.0f} to {hi:.0f} %), median error {np.median(e):.2f}, worst {e.max():.2f}; " + "; ".join("film %s %d of %d, median %.2f" % (f, sum(o for o, x in zip(ok, k) if x[0] == f), sum(x[0] == f for x in k), np.median([y for y, x in zip(e, k) if x[0] == f])) for f in "AB" if any(x[0] == f for x in k)))
    full = [v for v in R if all(x in R[v] for x in K)]
    for a, b in ((TWO + ", first count", OLD + ", first count"), (TWO, OLD), (NAME["dense"], OLD), (NAME["near"], OLD), (TWO, NAME["dense"]), (TWO, NAME["near"])):
        if a in full and b in full and not (s == "both sets" and "first count" not in a) and not (s == "second set" and "first count" in a):
            print(f"   {a}  -  {b}: {compare(a, b, K)}")
            if s != "both sets":
                for f in "AB": print(f"      film {f}: {compare(a, b, [x for x in K if x[0] == f])}")
print("== other card, first set: cases aligned on one card and not on the other:", {v: [k[0] + str(k[1]) for k in SETS["first set"] if (R[v][k] <= 1) != (R[v + ", first count"][k] <= 1)] for v in (OLD, TWO)})
print("== exploratory, focus steps too large by a factor, film A")
for (s, v), r in sorted(steps.items()): print(f"{s} {v}: aligned {sum(e <= 1 for e in r.values())} of {len(r)} {sorted(r.values())}")
near = lambda x: 1.004 if x == 1 else x      # printed as 1.00 = not told from the limit: counted as outside (case B 183, recalculated from its ten errors: 1.004)
T, V = {OLD: {}, TWO: {}}, {5: {}, 9: {}}; third = [("A", c) for c in range(169, 177)] + [("B", c) for c in range(177, 185)]; used = []
for l in open(D / "time_limit.txt"):
    q = l.split("|")
    if q[0] == "ROUND": T[OLD][q[1], int(q[2])] = near(float(q[4])); T[TWO][q[1], int(q[2])] = near(float(q[6]))
    if q[0] == "LIMIT": used.append(int(q[3].split(":")[1]))
for l in open(D / "rival_thin_film.txt"):
    q = l.split("|")
    if q[0] == "RIVAL": e = [near(float(x)) for x in q[4].split()]; V[5][q[1], int(q[2])] = e[4]; V[9].update({(q[1], int(q[2])): e[8]} if len(e) > 8 else {})
R.update(T); print(f"== third set, {len(third)} new misalignments, with the program's time limit on; {min(used)} to {max(used)} s per case")
def line(name, r, k): e = np.array([r[x] for x in k]); print(f"{name}: {(e <= 1).sum()} of {len(k)} (3 nm {sum(r[x] <= 1 for x in k if x[0] == 'A')}, 5 nm {sum(r[x] <= 1 for x in k if x[0] == 'B')}), median error {np.median(e):.2f}, best {e.min():.2f}, worst {e.max():.2f}")
for v in (OLD, TWO): line(v, T[v], third)
print(f"   {TWO}  -  {OLD}: {compare(TWO, OLD, third)}")
for v, r in V.items():
    for s, k in (("second set", SETS["second set"]), ("third set", third)):
        if all(x in r for x in k): line(f"classical rival, {v} rounds, {s}", r, k)
