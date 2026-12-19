import pickle, sys, importlib.util, math, time
import numpy as np
from scipy import ndimage as ndi

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
BIG = 4096


def score(found, ps, params):
    ps = [p for p in ps if params["size_nm"][0] <= p["eqd"] <= params["size_nm"][1]
          and params["aspect"][0] <= p["asp"] <= params["aspect"][1]]
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["eqd"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(true=len(ps), found=len(found), tp=tp, prec=round(prec, 3), rec=round(rec, 3), f1=round(f1, 3))


def load(seed):
    d = pickle.load(open(LAB + "e6_seed%d.pkl" % seed, "rb"))
    recs = d["rec"]
    big = [r for r in recs if r["n"] == 4096][0]
    cals = [r["data"] for r in recs if r["n"] == 1024]
    return d, big["data"], big["pix"], cals


def analyse(seed, verbose=True):
    d, big, pix, cals = load(seed)
    params = d["params"]
    lo = params["size_nm"][0]
    x0n, y0n = d["truth"]["centre_nm"]
    lit = big > 0.5 * float(np.median(big[1800:2300, 1800:2300]))
    lit = ndi.binary_erosion(lit, structure=np.ones((3, 3)), iterations=40)
    half_c = int(min(BIG // 2 - 8, (3000 + 450.0) / pix))
    sl = slice(BIG // 2 - half_c, BIG // 2 + half_c)
    crop, valid = big[sl, sl], lit[sl, sl]
    start_px, sc, ang = mod._start_offset(big, pix, lit, cals[0], 2.93603396)
    A, scs, Sg = mod._axes(mod._binn(big, 4), cals[1:3], 1000.0, pix * 4)
    Q = mod._orient(Sg)
    print("seed", seed, params, "start", start_px - 2047.5, sc, ang, "axes scores", scs, "Q", Q.round(3).tolist())
    t0 = time.time()
    objs, sig = mod._detect(crop, pix, max(lo * 0.8, 3.0), valid)
    print(" detect %.1f s, n objects %d" % (time.time() - t0, len(objs)))
    origin = BIG // 2 - half_c
    allo = []
    for (cy, cx, area, major, minor, depth) in objs:
        eqd, asp = mod._eqd_aspect(major, minor, area, pix)
        full = np.array([cx + origin, cy + origin])
        off = Q @ ((full - start_px) * pix)
        allo.append(dict(x=x0n + off[0], y=y0n + off[1], eqd=eqd, asp=asp, depth=depth, area=area))
    return d, params, allo, Q


if __name__ == "__main__":
    for seed in [int(s) for s in sys.argv[1:]]:
        d, params, allo, Q = analyse(seed)
        amin, amax = params["aspect"]
        lo, hi = params["size_nm"]
        found = [(o["x"], o["y"]) for o in allo if lo <= o["eqd"] <= hi and amin * 0.8 <= o["asp"] <= amax * 1.25
                 and abs(o["x"] - d["truth"]["centre_nm"][0]) < 3000 and abs(o["y"] - d["truth"]["centre_nm"][1]) < 3000]
        print(" score", score(found, d["particles"], params))
        # positional-only diagnostics: match all detections with all truth particles (any size)
        tp = np.array([[p["x"], p["y"]] for p in d["particles"]])
        dd = np.array([np.min(np.hypot(tp[:, 0] - o["x"], tp[:, 1] - o["y"])) for o in allo])
        print(" detections: nearest truth distance pct", np.percentile(dd, [10, 25, 50, 75, 90]).round(1))
