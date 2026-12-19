import json, sys, math, importlib.util
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skl", sys.argv[1])
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
TH = math.radians(83.75)
M = np.array([[math.cos(TH), -math.sin(TH)], [math.sin(TH), math.cos(TH)]]) @ np.diag([1.0, -1.0])
px = 2.93603396
rows = []
for seed, fn, jn in [(157, LAB + "f1_157.npy", LAB + "f1_157.json"), (89, LAB + "f2_89_start.npy", LAB + "f2_89.json"),
                     (370, LAB + "f2_370_start.npy", LAB + "f2_370.json")]:
    J = json.load(open(jn))
    if "last" in J:
        cen_true = np.array(J["last"]["centre_nm"]); objs = J["last"]["objects"]["particles"]
    else:
        cen_true = np.array(J["start"]["true_centre"]); objs = J["start"]["objects"]
    d = np.load(fn); rel = sk._flat(d); n = d.shape[0]; c0 = (n - 1) / 2.0
    blobs = sk._detect(rel, px, False)
    rods = [p for p in objs if "L" in p["size_nm"]]
    for p in rods:
        u = (np.array([p["x_nm"], p["y_nm"]]) - cen_true) / px
        cr = M @ u + c0
        if not (30 < cr[0] < n - 30 and 30 < cr[1] < n - 30):
            continue
        best = None
        for b in blobs:
            dd = math.hypot(b["x"] - cr[0], b["y"] - cr[1])
            if dd < 8 and (best is None or dd < best[0]):
                best = (dd, b)
        s = p["size_nm"]
        if best:
            b = best[1]
            L, w = b["len_nm"], max(b["width_nm"], 1.0)
            eq = (1.5 * w * w * L) ** (1 / 3)
            rows.append((s["L"], s["d"], p["equivalent_diameter_nm"], L, w, eq, L / w))
        else:
            rows.append((s["L"], s["d"], p["equivalent_diameter_nm"], np.nan, np.nan, np.nan, np.nan))
R = np.array(rows)
ok = np.isfinite(R[:, 3])
print("rods in frames", len(R), "detected", ok.sum())
print("true L, d, eqd | est L, w, eqd, aspect")
for r in R[np.argsort(R[:, 0])][::4]:
    print(np.round(r, 1))
Rk = R[ok]
print("median est/true L %.2f, width %.2f, eqd %.2f" % (np.median(Rk[:, 3] / Rk[:, 0]), np.median(Rk[:, 4] / Rk[:, 1]), np.median(Rk[:, 5] / Rk[:, 2])))
print("true aspect pct", np.percentile(R[:, 0] / R[:, 1], [0, 25, 50, 75, 100]))
print("est aspect pct", np.nanpercentile(R[:, 6], [0, 25, 50, 75, 100]))
