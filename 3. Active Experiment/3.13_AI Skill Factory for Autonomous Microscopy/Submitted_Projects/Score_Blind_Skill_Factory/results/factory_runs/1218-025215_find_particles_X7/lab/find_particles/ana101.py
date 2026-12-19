"""Offline rule sweep on stored candidates of two round-particle seeds (487 new, 7 old). Ground truth only to score."""
import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"


def load(seed):
    if seed == 487:
        d = json.load(open(LAB + "exp101_s487.json"))
        kept = d["kept"]
        truth = d["truth"]
        params = d["params"]
    else:
        d = json.load(open(LAB + "exp70_s%d.json" % seed))
        keys = d["keys"]
        kk = ["x", "y", "col", "row", "eq", "aspect", "z", "weak", "centrality", "n_views"]
        kept = [dict(zip(kk, r)) for r in d["kept"]]
        truth = d["truth"]
        params = d["params"]
    return kept, truth, params


def score(sel, truth, params):
    lo, hi = params["size_nm"]
    alo, ahi = params["aspect"]
    ps = [t for t in truth if lo <= t[2] <= hi and alo <= t[3] <= ahi]
    used = set()
    tp = 0
    for d in sel:
        for i, t in enumerate(ps):
            if i not in used and math.hypot(t[0] - d["x"], t[1] - d["y"]) <= 0.5 * t[2] + 5:
                used.add(i)
                tp += 1
                break
    n = len(sel)
    p = tp / n if n else 0
    r = tp / len(ps)
    f = 2 * p * r / (p + r) if p + r else 0
    return n, tp, len(ps), round(p, 3), round(r, 3), round(f, 3)


for seed in (487, 7):
    kept, truth, params = load(seed)
    lo, hi = params["size_nm"]
    alo, ahi = params["aspect"]
    print("seed", seed, params, "kept", len(kept))
    inreg = [d for d in kept if abs(d["x"]) < 3000 + 5000]

    def base(d, lo_f=1.0, hi_f=1.0, nv=1, zmax=None, asp=1.25):
        if d.get("weak"):
            return False
        if not (lo_f * lo <= d["eq"] <= hi_f * hi):
            return False
        if d["aspect"] > asp * ahi:
            return False
        if d["n_views"] < nv:
            return False
        if zmax is not None and d["z"] > zmax:
            return False
        return True
    rules = {
        "base": dict(),
        "nv>=2": dict(nv=2),
        "nv>=3": dict(nv=3),
        "z<-6": dict(zmax=-6),
        "z<-8": dict(zmax=-8),
        "z<-10": dict(zmax=-10),
        "lo0.8": dict(lo_f=0.8),
        "lo0.8,hi1.2": dict(lo_f=0.8, hi_f=1.2),
        "lo0.8,nv2": dict(lo_f=0.8, nv=2),
        "lo0.7,nv2": dict(lo_f=0.7, nv=2),
        "lo0.7,nv2,z-6": dict(lo_f=0.7, nv=2, zmax=-6),
        "asp1.0": dict(asp=1.0),
        "asp1.5": dict(asp=1.5),
        "asp2.0": dict(asp=2.0),
    }
    for name, kw in rules.items():
        sel = [d for d in kept if base(d, **kw)]
        print("  %-16s n %4d tp %3d true %3d P %.3f R %.3f F1 %.3f" % ((name,) + score(sel, truth, params)))
    # matched features
    ps = [t for t in truth if lo <= t[2] <= hi and alo <= t[3] <= ahi]
    sel = [d for d in kept if base(d)]
    m_nv = {}
    for d in sel:
        hit = any(math.hypot(t[0] - d["x"], t[1] - d["y"]) <= 0.5 * t[2] + 5 for t in ps)
        m_nv.setdefault(min(d["n_views"], 5), []).append(hit)
    print("  matched fraction by n_views (selected):", {k: (len(v), round(float(np.mean(v)), 2)) for k, v in sorted(m_nv.items())})
    # candidate recall: wanted with any candidate within tol; and the size estimate of those
    ratio = []
    nocand = 0
    for t in ps:
        best = None
        for d in kept:
            if math.hypot(t[0] - d["x"], t[1] - d["y"]) <= 0.5 * t[2] + 5 and not d.get("weak"):
                if best is None or abs(d["eq"] - t[2]) < abs(best["eq"] - t[2]):
                    best = d
        if best is None:
            nocand += 1
        else:
            ratio.append(best["eq"] / t[2])
    ratio = np.array(ratio)
    print("  wanted with no non-weak candidate:", nocand, "of", len(ps), " est/true q10/50/90", np.percentile(ratio, [10, 50, 90]).round(2))
