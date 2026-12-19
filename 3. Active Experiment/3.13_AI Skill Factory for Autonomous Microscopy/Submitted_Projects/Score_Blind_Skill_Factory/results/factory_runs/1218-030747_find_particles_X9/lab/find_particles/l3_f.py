"""Offline (fast, from l3_e pickle): el_max / c variants for the outline detector, seed 28."""
import pickle, math, sys
import numpy as np
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed = int(sys.argv[1])
r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
f = pickle.load(open(LAB + "l3_e_seed%d.pkl" % seed, "rb"))
dark_t, edge_t = f["dark"], f["edge"]
px = float(np.load(LAB + "exp1_tiles_seed%d.npz" % seed)["px"])
lo, hi = r["params"]["size_nm"]; asp = r["params"]["aspect"]
A = np.array(r["out"]["log"]["axis_matrix_A"]); x0, y0 = r["centre"]
cent = [np.array([x0 + c[0], y0 + c[1]]) for c in r["out"]["log"]["tile_centres_rel_nm"]]
n = 1024
allp = [p for p in r["parts"] if abs(p["sx"] - x0) <= 3300 and abs(p["sy"] - y0) <= 3300]
P = np.array([[p["sx"], p["sy"]] for p in allp]); D = np.array([p["equivalent_diameter_nm"] for p in allp])
isw = np.array([(lo <= p["equivalent_diameter_nm"] <= hi and asp[0] <= p["asp"] <= asp[1]) for p in allp])
wanted_idx = [i for i, p in enumerate(allp) if isw[i] and abs(p["sx"] - x0) <= 3000 and abs(p["sy"] - y0) <= 3000]


def f1_of(dets):
    keep = []
    for (x, y, dd, e) in sorted(dets, key=lambda t: -t[3]):
        if abs(x - x0) > 3000 or abs(y - y0) > 3000:
            continue
        if any(math.hypot(x - xk, y - yk) < 0.5 * max(dd, dk) + 4.0 for (xk, yk, dk, _) in keep):
            continue
        keep.append((x, y, dd, e))
    used, tp = set(), 0
    for (x, y, dd, e) in keep:
        for i in wanted_idx:
            if i not in used and math.hypot(P[i, 0] - x, P[i, 1] - y) <= 0.5 * D[i] + 5:
                used.add(i); tp += 1
                break
    prec = tp / max(len(keep), 1); rec = tp / len(wanted_idx)
    return len(keep), tp, round(prec, 3), round(rec, 3), round(2 * prec * rec / max(prec + rec, 1e-9), 3)


def build(el_max=2.0, c_override=None, pair_el=None):
    pa = []
    for ti in range(len(dark_t)):
        for (cx, cy, dd, _, _) in dark_t[ti]:
            for ed in edge_t[ti]:
                if pair_el is not None and ed["el"] > pair_el:
                    continue
                if math.hypot(cx - ed["cx"], cy - ed["cy"]) * px < 0.35 * dd:
                    pa.append(ed["d"] - dd)
    c = float(np.median(pa)) if c_override is None else c_override
    dets = []
    for ti in range(len(dark_t)):
        found = [(cx, cy, dd, e) for (cx, cy, dd, _, e) in dark_t[ti]]
        nd = len(found)
        for ed in edge_t[ti]:
            if ed["el"] > el_max:
                continue
            de = ed["d"] - c
            if de < lo or de > hi:
                continue
            if any(math.hypot(ed["cx"] - cx, ed["cy"] - cy) * px < 0.5 * max(de, dd) + 4.0 for (cx, cy, dd, _) in found[:nd]):
                continue
            found.append((ed["cx"], ed["cy"], de, ed["e"]))
        for (cx, cy, dd, e) in found:
            dv = np.array([(cx - (n - 1) / 2.0) * px, (cy - (n - 1) / 2.0) * px])
            Pw = cent[ti] + A.T @ dv
            dets.append((Pw[0], Pw[1], dd, e))
    return dets, c, len(pa)


for el in (1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0):
    for pe in (None, el):
        dets, c, npairs = build(el_max=el, pair_el=pe)
        print("el_max %.1f pair_el %s c=%.1f pairs %d: %s" % (el, pe, c, npairs, f1_of(dets)))
for c0 in (16, 20, 24, 28):
    dets, c, npairs = build(el_max=1.6, c_override=c0)
    print("el_max 1.6 c=%d: %s" % (c0, f1_of(dets)))
