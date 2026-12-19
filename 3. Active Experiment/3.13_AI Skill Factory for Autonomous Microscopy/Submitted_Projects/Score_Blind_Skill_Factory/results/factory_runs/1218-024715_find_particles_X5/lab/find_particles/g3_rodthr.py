import json, sys, math, importlib.util
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skl", sys.argv[1])
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
TH = math.radians(83.75)
M = np.array([[math.cos(TH), -math.sin(TH)], [math.sin(TH), math.cos(TH)]]) @ np.diag([1.0, -1.0])
px = 2.93603396
cases = [(157, LAB + "f1_157.npy", LAB + "f1_157.json"), (89, LAB + "f2_89_start.npy", LAB + "f2_89.json"),
         (370, LAB + "f2_370_start.npy", LAB + "f2_370.json")]
data = []
for seed, fn, jn in cases:
    J = json.load(open(jn))
    if "last" in J:
        cen_true = np.array(J["last"]["centre_nm"]); objs = J["last"]["objects"]["particles"]
    else:
        cen_true = np.array(J["start"]["true_centre"]); objs = J["start"]["objects"]
    d = np.load(fn); rel = sk._flat(d)
    data.append((seed, rel, cen_true, objs, d.shape[0]))
blobs_cache = {}
for k in (1.0, 0.8, 0.6, 0.5, 0.4):
    for size in ([10.0, 30.0], [20.0, 60.0], [40.0, 120.0]):
        tot = [0, 0, 0]
        for seed, rel, cen_true, objs, n in data:
            key = seed
            if key not in blobs_cache:
                blobs_cache[key] = sk._detect(rel, px, False)
            blobs = blobs_cache[key]
            c0 = (n - 1) / 2.0
            det = []
            for b in blobs:
                if b["edge"] < 6 or not (30 < b["x"] < n - 30 and 30 < b["y"] < n - 30):
                    continue
                L, w = b["len_nm"], max(b["width_nm"], 1.0)
                ar = L / w
                if ar < 3.0 * k:
                    continue
                eqd = (1.5 * w * w * L) ** (1 / 3)
                if size[0] <= eqd <= size[1]:
                    det.append((b["x"], b["y"]))
            tr = []
            for p in objs:
                s = p["size_nm"]
                a = (s["L"] / s["d"]) if "L" in s else 1.0
                e = p["equivalent_diameter_nm"]
                if size[0] <= e <= size[1] and a >= 3.0:
                    cr = M @ ((np.array([p["x_nm"], p["y_nm"]]) - cen_true) / px) + c0
                    if 30 < cr[0] < n - 30 and 30 < cr[1] < n - 30:
                        tr.append((cr, e))
            used = set(); tp = 0
            for dp in det:
                for i, (cr, e) in enumerate(tr):
                    if i not in used and math.hypot(cr[0] - dp[0], cr[1] - dp[1]) * px <= 0.5 * e + 5:
                        used.add(i); tp += 1; break
            tot[0] += len(tr); tot[1] += len(det); tot[2] += tp
        prec = tot[2] / max(tot[1], 1); rec = tot[2] / max(tot[0], 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        print("k=%.1f size %s: true %d found %d matched %d prec %.2f rec %.2f f1 %.2f" % (k, size, tot[0], tot[1], tot[2], prec, rec, f1))
