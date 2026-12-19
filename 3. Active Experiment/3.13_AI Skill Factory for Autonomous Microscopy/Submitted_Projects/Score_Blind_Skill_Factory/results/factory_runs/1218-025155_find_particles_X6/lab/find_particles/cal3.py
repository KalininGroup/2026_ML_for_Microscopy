import pickle, math, sys, importlib.util
import numpy as np
from scipy.spatial import cKDTree

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rows = []
for seed in (354, 390):
    d = pickle.load(open(LAB + "t3_seed%d.pkl" % seed, "rb"))
    out = d["out"]
    px, pxr = out["pixel_nm"], out["pixel_ref_nm"]
    scale = px / pxr
    dd = np.array(out["register_shift_ref_px"])
    cb = (np.array([511.5, 511.5]) + dd) / scale
    th = math.radians(out["axes_angle_deg"])
    M = np.array([[math.cos(th), -math.sin(th)], [-math.sin(th), math.cos(th)]])
    M = np.stack([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]], axis=1)
    M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    Minv = np.linalg.inv(M)
    cen = np.array(d["truth"]["centre_nm"])
    P = d["particles"]
    T = np.array([[p["x"], p["y"]] for p in P])
    tree = cKDTree(T)
    n_all = 0
    for det in d["dets"]:
        if det["border"]:
            continue
        w = px * (Minv @ (np.array([det["row"], det["col"]]) - cb)) + cen
        deq, asp = mod._size_aspect(det, px)
        dist, i = tree.query(w)
        p = P[i]
        rows.append((seed, p["shape"], p["deq"], p["asp"], deq, asp, dist, det["area"], det["major"], det["minor"], 0.5 * p["deq"] + 5))
rows_a = rows
import collections
print("n dets", len(rows))
for shape in ("sphere", "cube", "rod"):
    r = [x for x in rows if x[1] == shape and x[6] <= x[10]]
    print(shape, "matched dets", len(r))
    if not r:
        continue
    tdeq = np.array([x[2] for x in r]); mdeq = np.array([x[4] for x in r]); masp = np.array([x[5] for x in r])
    ratio = mdeq / tdeq
    print("  deq measured/true median %.2f  p10 %.2f p90 %.2f" % (np.median(ratio), np.percentile(ratio, 10), np.percentile(ratio, 90)))
    print("  measured aspect pct 10/50/90", np.percentile(masp, [10, 50, 90]).round(2))
    for lo, hi in ((0, 12), (12, 20), (20, 30), (30, 45), (45, 200)):
        s = (tdeq >= lo) & (tdeq < hi)
        if s.sum() > 2:
            print("   true deq %d-%d n %d  meas/true median %.2f  meas aspect median %.2f" % (lo, hi, s.sum(), np.median(ratio[s]), np.median(masp[s])))
# unmatched dets: how many and their sizes
un = [x for x in rows if x[6] > x[10]]
print("unmatched dets", len(un), "of", len(rows), "sizes (meas deq) pct", np.percentile([x[4] for x in un], [10, 50, 90]).round(1))
# per truth particle recall
for seed in (354, 390):
    d = pickle.load(open(LAB + "t3_seed%d.pkl" % seed, "rb"))
    out = d["out"]
    px, pxr = out["pixel_nm"], out["pixel_ref_nm"]
    scale = px / pxr
    cb = (np.array([511.5, 511.5]) + np.array(out["register_shift_ref_px"])) / scale
    th = math.radians(out["axes_angle_deg"])
    M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    Minv = np.linalg.inv(M)
    cen = np.array(d["truth"]["centre_nm"])
    W = np.array([px * (Minv @ (np.array([x["row"], x["col"]]) - cb)) + cen for x in d["dets"]])
    tree = cKDTree(W)
    res = collections.defaultdict(lambda: [0, 0])
    for p in d["particles"]:
        dist, i = tree.query([p["x"], p["y"]])
        hit = dist <= 0.5 * p["deq"] + 5
        key = (p["shape"], 0 if p["deq"] < 15 else 1 if p["deq"] < 30 else 2)
        res[key][0] += 1
        res[key][1] += int(hit)
    print("seed", seed, "recall (any detection) by shape/size class (0:<15, 1:15-30, 2:>30):", {k: tuple(v) for k, v in sorted(res.items())})
