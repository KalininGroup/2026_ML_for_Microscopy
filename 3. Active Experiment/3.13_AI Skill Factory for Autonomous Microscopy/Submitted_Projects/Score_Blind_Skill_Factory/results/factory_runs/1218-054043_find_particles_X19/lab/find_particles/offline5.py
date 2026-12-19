"""Offline (no twin): does the measured rod length l follow L * sin(angle to beam)? Uses exp4.pkl detections and the
true particle list (development only)."""
import pickle
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import bench

LAB = "results/factory_runs/1218-054043_find_particles_X19/lab/find_particles/"
sk = bench()
out = pickle.load(open(LAB + "exp4.pkl", "rb"))
for SEED, o in out.items():
    det = o["det"]; ox, oy = o["off"]
    dxy = np.stack([det[:, 0] + ox, det[:, 1] + oy], 1)
    cx, cy = dxy.mean(0)
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3300, cy - 3300, cx + 3300, cy + 3300)
    want = [p for p in ps if 40 <= p["equivalent_diameter_nm"] <= 120 and sk._aspect(p) >= 3]
    tr = cKDTree(dxy)
    p0 = want[0]
    print("SEED", SEED, "n wanted in this region", len(want))
    print("example orientation_matrix", np.round(np.array(p0["orientation_matrix"]), 3).tolist(), "uvw", p0["beam_direction_uvw"],
          "euler", p0["euler_bunge_deg"], p0["shape"], p0["material"])
    rows = []
    for p in want:
        M = np.array(p["orientation_matrix"], float)
        L = p["size_nm"]["L"]
        dd, ii = tr.query([p["x_nm"], p["y_nm"]])
        if dd > 0.5 * p["equivalent_diameter_nm"] + 5:
            continue
        r = det[ii]
        # candidate rod axes: each column / row of M; projection factor sin(angle to beam z)
        f = []
        for k in range(3):
            f.append(np.sqrt(max(0.0, 1 - M[2, k] ** 2)))       # axis = column k, beam = z
        for k in range(3):
            f.append(np.sqrt(max(0.0, 1 - M[k, 2] ** 2)))       # axis = row k
        rows.append([r[6] / L] + f + [p["equivalent_diameter_nm"], r[2]])
    R = np.array(rows)
    print(" n matched", len(R))
    for k, name in enumerate(["col0", "col1", "col2", "row0", "row1", "row2"]):
        c = np.corrcoef(R[:, 0], R[:, 1 + k])[0, 1]
        print("  corr(meas l / L, sin(angle) with axis=%s) = %.3f   median proj %.3f" % (name, c, np.median(R[:, 1 + k])))
    # uvw metrics
    print(" measured l/L percentiles 10/50/90:", np.percentile(R[:, 0], [10, 50, 90]).round(2))
    # all rods in region: how are projected lengths distributed
    best = int(np.argmax([abs(np.corrcoef(R[:, 0], R[:, 1 + k])[0, 1]) for k in range(6)]))
    print(" best candidate", best, "projection factor of ALL wanted rods percentiles 10/50/90:")
    allf = []
    for p in want:
        M = np.array(p["orientation_matrix"], float)
        allf.append(np.sqrt(max(0.0, 1 - (M[2, best] if best < 3 else M[best - 3, 2]) ** 2)) if True else 0)
    print(np.percentile(allf, [10, 50, 90]).round(2))
