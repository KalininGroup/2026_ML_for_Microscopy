"""Offline: detection + classification on single start frames (true mapping known), per-frame F1."""
import json, sys, math, importlib.util
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SKILL = sys.argv[1]
spec = importlib.util.spec_from_file_location("skl", SKILL)
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)

TH = math.radians(83.75)
R = np.array([[math.cos(TH), -math.sin(TH)], [math.sin(TH), math.cos(TH)]])
M = R @ np.diag([1.0, -1.0])        # specimen px offset -> image (col,row) offset
px = 2.93603396
cases = [(157, LAB + "f1_157.npy", LAB + "f1_157.json", [20.0, 60.0], [1.0, 1.6]),
         (89, LAB + "f2_89_start.npy", LAB + "f2_89.json", [10.0, 30.0], [1.0, 1.6]),
         (370, LAB + "f2_370_start.npy", LAB + "f2_370.json", [20.0, 60.0], [3.0, 50.0])]
extra = [([20.0, 60.0], [3.0, 50.0]), ([10.0, 30.0], [3.0, 50.0]), ([40.0, 120.0], [1.0, 1.6]), ([40.0, 120.0], [3.0, 50.0]), ([20.0, 60.0], [1.0, 1.6]), ([10.0, 30.0], [1.0, 1.6])]
for seed, fn, jn, size, asp in cases:
    J = json.load(open(jn))
    if "last" in J:
        cen_true = np.array(J["last"]["centre_nm"]); objs = J["last"]["objects"]["particles"]
    else:
        cen_true = np.array(J["start"]["true_centre"]); objs = J["start"]["objects"]
    d = np.load(fn)
    rel = sk._flat(d)
    for size, asp in [(size, asp)] + [e for e in extra if (e[0], e[1]) != (size, asp)]:
        round_like = asp[0] < 2.0
        blobs = sk._detect(rel, px, round_like)
        n = d.shape[0]; c0 = (n - 1) / 2.0
        det = [b for b in blobs if b["edge"] >= 6 and sk._wanted(b, size, asp)]
        # truth in image px
        tr = []
        for p in objs:
            e = p["equivalent_diameter_nm"]
            s = p["size_nm"]
            a = (s["L"] / max(s.get("d", 1e-6), 1e-6)) if "L" in s else 1.0
            if size[0] <= e <= size[1] and asp[0] <= a <= asp[1]:
                u = (np.array([p["x_nm"], p["y_nm"]]) - cen_true) / px
                cr = M @ u + c0
                if 30 < cr[0] < n - 30 and 30 < cr[1] < n - 30:
                    tr.append((cr, e))
        dets = [np.array([b["x"], b["y"]]) for b in det if 30 < b["x"] < n - 30 and 30 < b["y"] < n - 30]
        used = set(); tp = 0
        for dpt in dets:
            for i, (cr, e) in enumerate(tr):
                if i not in used and math.hypot(*(cr - dpt)) * px <= 0.5 * e + 5:
                    used.add(i); tp += 1; break
        prec = tp / len(dets) if dets else 0.0
        rec = tp / len(tr) if tr else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        print("seed %d size %s asp %s: true %d found %d matched %d prec %.2f rec %.2f f1 %.2f" % (seed, size, asp, len(tr), len(dets), tp, prec, rec, f1))
