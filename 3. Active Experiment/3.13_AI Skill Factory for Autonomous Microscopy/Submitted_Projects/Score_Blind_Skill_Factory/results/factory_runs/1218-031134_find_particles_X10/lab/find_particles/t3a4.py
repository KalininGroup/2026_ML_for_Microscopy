import math, sys
import numpy as np
from factory.twin import bench
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import det3
LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
sk = bench()
PIX = 2.936
M = np.array([[0.10739117, 0.99614264], [0.99650049, -0.10978715]])
M = M / np.sqrt(abs(np.linalg.det(M)))
c0 = np.array([-981.11878467, -825.19666281])
img = np.load(LAB + "t3e1_ref.npy").astype(float)
n = img.shape[0]
half = n * PIX / 2
ps = sk._particles("MgO_Au_ZnO_powder", c0[0] - half, c0[1] - half, c0[0] + half, c0[1] + half)
print("true in tile", len(ps))
for lo_nm in (10, 20, 40):
    dets, sig = det3.detect(img, PIX, lo_nm)
    print("lo", lo_nm, "n det", len(dets), "sig", sig)
    pts = []
    for o in dets:
        q = np.array([o["x"] - (n - 1) / 2, o["y"] - (n - 1) / 2]) * PIX
        X = c0 + M.T @ q
        pts.append(X)
    pts = np.array(pts)
    # match each true particle to nearest detection; report by population
    for pop in ("MgO cube", "ZnO rod", "Au sphere"):
        sel = [p for p in ps if p["population"] == pop]
        hit = 0; err = []; ratio = []
        for p in sel:
            d = np.hypot(pts[:, 0] - p["x_nm"], pts[:, 1] - p["y_nm"])
            j = int(np.argmin(d))
            tol = 0.5 * p["equivalent_diameter_nm"] + 5
            if d[j] <= tol:
                hit += 1; err.append(d[j])
                o = dets[j]
                if pop == "MgO cube":
                    eq = 1.2407 * math.sqrt(o["area"]) * PIX
                elif pop == "Au sphere":
                    eq = math.sqrt(4 * o["area"] / math.pi) * PIX
                else:
                    w = o["minor"] / 1.1547 * PIX; L = o["major"] / 1.1547 * PIX
                    eq = (1.5 * w * w * L) ** (1 / 3)
                ratio.append(eq / p["equivalent_diameter_nm"])
        print("  ", pop, len(sel), "detected", hit, "pos err med", np.median(err).round(1) if err else None,
              "eqd ratio med", np.median(ratio).round(2) if ratio else None, "p10/p90", np.percentile(ratio, [10, 90]).round(2) if ratio else None)
        # missed ones by size
        miss = [p["equivalent_diameter_nm"] for p in sel if np.min(np.hypot(pts[:, 0] - p["x_nm"], pts[:, 1] - p["y_nm"])) > 0.5 * p["equivalent_diameter_nm"] + 5]
        print("     missed eqd:", np.round(sorted(miss), 0)[:30])
