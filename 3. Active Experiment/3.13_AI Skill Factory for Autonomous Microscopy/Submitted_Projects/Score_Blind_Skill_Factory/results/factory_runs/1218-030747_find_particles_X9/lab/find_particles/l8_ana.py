"""Offline analysis of stored tiles (seed s) with the loop5/try1 detectors; ground truth used for diagnosis only.
usage: l8_ana.py seed"""
import importlib.util, math, pickle, sys
import numpy as np

SK = "results/factory_runs/1218-030747_find_particles_X9/loop5/find_particles/try1/skill.py"
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
spec = importlib.util.spec_from_file_location("cand", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "l8_s%d.pkl" % seed, "rb"))
dump = D["dump"]; P = D["P"]; params = D["params"]
lo, hi = params["size_nm"]; asp = tuple(params["aspect"])
A = dump["A"]; x0, y0 = dump["x0"], dump["y0"]
tiles = dump["tiles"]
inwin = lambda p: abs(p["x"] - x0) <= 3000 and abs(p["y"] - y0) <= 3000
W = [p for p in P if lo <= p["d"] <= hi and asp[0] <= p["asp"] <= asp[1] and inwin(p)]
Pin = [p for p in P if inwin(p)]
print("seed", seed, params, "wanted in window", len(W), "all particles in window", len(Pin), D["det"])
px = np.array([[p["x"], p["y"]] for p in P]); pd = np.array([p["d"] for p in P])


def nearest(x, y):
    d = np.hypot(px[:, 0] - x, px[:, 1] - y)
    i = int(np.argmin(d))
    return i, float(d[i])


def is_tp(x, y):
    d = np.hypot(px[:, 0] - x, px[:, 1] - y)
    for i in np.where(d <= 0.5 * pd + 5)[0]:
        p = P[i]
        if lo <= p["d"] <= hi and asp[0] <= p["asp"] <= asp[1]:
            return True, p
    return False, None


kv, uf = dump["kv"], dump["uf_nm"]
rows = []
for ti, t in enumerate(tiles):
    stats = {}
    fl = mod._flat(t["img"].astype(float), t["px"])
    dk = mod._detect(t["img"].astype(float), t["px"], lo, hi, asp, stats, flat=fl)
    eg = mod._edge_blobs(fl[0], fl[1], t["px"], lo, el_max=asp[1])
    n_ = t["img"].shape[0]
    for src_, lst in (("dark", dk), ("edge", eg)):
        for it in lst:
            cx, cy, dd = it[0], it[1], it[2]
            dvec = np.array([(cx - (n_ - 1) / 2.0) * t["px"], (cy - (n_ - 1) / 2.0) * t["px"]])
            Pp = t["centre"] + A.T @ dvec
            tp, p = is_tp(Pp[0], Pp[1])
            i, dn = nearest(Pp[0], Pp[1])
            rows.append(dict(src=src_, tile=ti, x=Pp[0], y=Pp[1], d=dd, el=it[3], edge=it[4], tp=tp, tdeq=(p["d"] if p else P[i]["d"]), tasp=(p["asp"] if p else P[i]["asp"]), dn=dn, shape=(p["shape"] if p else P[i]["shape"])))
print("rows", len(rows), "dark", sum(r["src"] == "dark" for r in rows), "edge", sum(r["src"] == "edge" for r in rows))
dkr = [r for r in rows if r["src"] == "dark"]
egr = [r for r in rows if r["src"] == "edge"]
print("DARK (size-filtered): tp rate %.2f of %d" % (np.mean([r["tp"] for r in dkr]), len(dkr)))
print(" dark: measured/true d ratio median (tp only) %.2f ; false: nearest-true-d hist" % np.median([r["d"] / r["tdeq"] for r in dkr if r["tp"]]))
for r_ in (False, True):
    sel = [r for r in dkr if r["tp"] == r_]
    print("  tp=%s n=%d  meas d pct(10,50,90)=%s  true d pct=%s  tasp pct=%s  dn pct=%s" % (r_, len(sel), np.percentile([r["d"] for r in sel], [10, 50, 90]).round(0), np.percentile([r["tdeq"] for r in sel], [10, 50, 90]).round(0), np.percentile([r["tasp"] for r in sel], [10, 50, 90]).round(2), np.percentile([r["dn"] for r in sel], [10, 50, 90]).round(0)))
print("EDGE (raw d, before offset; elongation<=asp1):")
for r_ in (False, True):
    sel = [r for r in egr if r["tp"] == r_ or True]
# edge regions: relationship raw d vs true d for regions close to a true particle (dn < 0.4 d)
close = [r for r in egr if r["dn"] < 0.35 * r["tdeq"] and r["tdeq"] >= 20]
print(" edge regions near a true particle (any size>=20nm): n=%d of %d" % (len(close), len(egr)))
xs = np.array([r["tdeq"] for r in close]); ys = np.array([r["d"] for r in close])
for a_, b_ in ((20, 40), (40, 60), (60, 80), (80, 120), (120, 400)):
    s = (xs >= a_) & (xs < b_)
    if s.sum() > 3:
        print("   true d %3d-%3d: n=%3d raw edge d - true d: median %.1f  std %.1f  | ratio median %.2f" % (a_, b_, s.sum(), np.median(ys[s] - xs[s]), np.std(ys[s] - xs[s]), np.median(ys[s] / xs[s])))
if len(close) > 10:
    c = np.polyfit(xs, ys, 1); print("   linear fit raw edge d = %.2f * d_true + %.1f" % (c[0], c[1]))
far = [r for r in egr if r["dn"] >= 0.35 * r["tdeq"] or r["tdeq"] < 20]
print(" edge regions not on a particle >= 20nm:", len(far))
# size filter of the skill (offset 26.7 => de = d - c)
c_edge = float(sys.argv[2]) if len(sys.argv) > 2 else 27.0
inb = [r for r in egr if lo <= r["d"] - c_edge <= hi]
print(" edge regions with d - %.1f in [lo,hi]: %d, of which tp %d (precision %.2f)" % (c_edge, len(inb), sum(r["tp"] for r in inb), np.mean([r["tp"] for r in inb])))
# what are the false ones among them
fa = [r for r in inb if not r["tp"]]
print("   false edge regions: tdeq pct(10,50,90) %s, dn/tdeq pct %s, shape counts %s" % (np.percentile([r["tdeq"] for r in fa], [10, 50, 90]).round(0), np.percentile([r["dn"] / r["tdeq"] for r in fa], [10, 50, 90]).round(2), {s: sum(1 for r in fa if r["shape"] == s) for s in set(r["shape"] for r in fa)}))
print("   of false: nearest true particle is wanted size but not matched (dn>0.5d+5):", sum(1 for r in fa if lo <= r["tdeq"] <= hi and asp[0] <= r["tasp"] <= asp[1]), " nearest d<lo:", sum(1 for r in fa if r["tdeq"] < lo), " nearest d>hi:", sum(1 for r in fa if r["tdeq"] > hi), " asp out:", sum(1 for r in fa if lo <= r["tdeq"] <= hi and not (asp[0] <= r["tasp"] <= asp[1])))
# misses
found_pos = np.array([[r["x"], r["y"]] for r in rows if (r["src"] == "dark") or (lo <= r["d"] - c_edge <= hi)])
miss = []
for p in W:
    d = np.hypot(found_pos[:, 0] - p["x"], found_pos[:, 1] - p["y"])
    if d.min() > 0.5 * p["d"] + 5:
        miss.append(p)
print("wanted", len(W), "missed by union of tile detections (before dedupe)", len(miss))
md = np.array([p["d"] for p in miss]); wd_ = np.array([p["d"] for p in W])
print(" true d of missed pct(10,50,90):", np.percentile(md, [10, 50, 90]).round(0), " all wanted:", np.percentile(wd_, [10, 50, 90]).round(0))
for a_, b_ in ((40, 55), (55, 70), (70, 90), (90, 120)):
    print("   d %3d-%3d: wanted %3d missed %3d" % (a_, b_, ((wd_ >= a_) & (wd_ < b_)).sum(), ((md >= a_) & (md < b_)).sum()))
print(" missed shapes:", {s: sum(1 for p in miss if p["shape"] == s) for s in set(p["shape"] for p in miss)}, " wanted shapes:", {s: sum(1 for p in W if p["shape"] == s) for s in set(p["shape"] for p in W)})
# for missed: is there an edge region (any size/any elongation after raw) close by, or a dark blob (any size)?
pickle.dump(dict(rows=rows, miss=miss, W=W), open(LAB + "l8_ana_s%d.pkl" % seed, "wb"))
