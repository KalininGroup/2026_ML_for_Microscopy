import pickle
import sys
import math
import numpy as np

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"


def load(seed):
    return pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))


def f1_of(found, want):
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(found) if found else 0
    rec = tp / len(want) if want else 1
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    return tp, len(found), len(want), f1


FORE = math.sqrt(3) / 2


def rule_current(q, lo, hi, alo, ahi):
    x, y, eqd, a, de, area, l, w, fill, depth = q
    return lo <= eqd <= hi and alo / 1.2 <= a <= ahi * 1.2


if __name__ == "__main__":
    for seed in [int(s) for s in sys.argv[1:]]:
        d = load(seed)
        lo, hi = d["params"]["size_nm"]
        alo, ahi = d["params"]["aspect"]
        tr = d["truth"]
        dets = np.array(d["dets"], dtype=float)
        want = [t for t in tr if lo <= t["D"] <= hi and alo <= t["a"] <= ahi]
        ret = [q for q in dets if rule_current(q, lo, hi, alo, ahi) and abs(q[0]) < 3000 and abs(q[1]) < 3000]
        print("seed", seed, "current rule:", f1_of([(q[0], q[1]) for q in ret], want))
        # false positives: what are they?
        used = set()
        print("  --- returned detections that do not match a wanted particle: nearest truth of any kind")
        for q in ret:
            hit = None
            for i, p in enumerate(want):
                if i not in used and math.hypot(p["x"] - q[0], p["y"] - q[1]) <= 0.5 * p["D"] + 5:
                    hit = i; used.add(i); break
            if hit is not None:
                continue
            dist = np.array([math.hypot(t["x"] - q[0], t["y"] - q[1]) for t in tr])
            k = int(np.argmin(dist))
            t = tr[k]
            ss = t["size"]
            print("  FP det D=%5.1f a=%4.2f l=%5.0f w=%5.1f fill=%.2f | nearest truth %s D=%5.1f a=%4.1f %s dist %4.0f" % (
                q[2], q[3], q[6], q[7], q[8], t["shape"], t["D"], t["a"], {kk: round(vv, 1) for kk, vv in ss.items()}, dist[k]))
