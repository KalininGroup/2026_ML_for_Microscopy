import pickle, sys, math
import numpy as np
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
for seed in (350, 26, 401):
    d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
    allp, dets, ox, oy = d["allp"], d["dets"], d["ox"], d["oy"]
    print("=== seed", seed, d["params"], "ndets", len(dets), "ntrue all", len(allp))
    # det cols: x, y, eqd, a, dA, L, W, dark
    X = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in allp])
    shape = np.array([p["shape"] for p in allp])
    D = np.array([p["equivalent_diameter_nm"] for p in allp], float)
    pd = np.array([p["size_nm"].get("d", np.nan) for p in allp], float)
    pL = np.array([p["size_nm"].get("L", np.nan) for p in allp], float)
    print("true census:", {s: int((shape == s).sum()) for s in set(shape)},
          " D quantiles per shape:", {s: np.percentile(D[shape == s], [5, 50, 95]).round(0).tolist() for s in set(shape)})
    # match det -> nearest true (within 12 nm), isolated
    rows = []
    for i, dt in enumerate(dets):
        dd = np.hypot(X[:, 0] - dt[0], X[:, 1] - dt[1])
        j = int(np.argmin(dd))
        # isolation: no other true within 120 nm
        dd2 = np.sort(dd)
        iso = dd2[1] > 120
        rows.append((j, dd[j], iso))
    # rods isolated
    rr = [(i, j) for i, (j, dist, iso) in enumerate(rows) if dist < 15 and iso and shape[j] == "rod"]
    print("isolated rods matched:", len(rr))
    if rr:
        W = np.array([dets[i, 6] for i, j in rr]); L = np.array([dets[i, 5] for i, j in rr]); dA = np.array([dets[i, 4] for i, j in rr])
        td = np.array([pd[j] for i, j in rr]); tL = np.array([pL[j] for i, j in rr]); tD = np.array([D[j] for i, j in rr])
        print(" W - d: median %.1f  std %.1f | corr(W,d) %.2f" % (np.median(W - td), np.std(W - td), np.corrcoef(W, td)[0, 1]))
        print(" L - Ltrue: median %.1f std %.1f" % (np.median(L - tL), np.std(L - tL)))
        print(" W/d ratio median %.2f; L/Lt median %.2f" % (np.median(W / td), np.median(L / tL)))
        for k in np.argsort(td)[:40]:
            print("   d %.0f L %.0f (D %.0f) -> W %.0f L %.0f dA %.0f dark %.1f" % (td[k], tL[k], tD[k], W[k], L[k], dA[k], dets[rr[k][0], 7]))
    # compact blobs: width distribution
    comp = dets[:, 3] < 1.6
    print(" all dets: dA percentiles 2/5/10/25/50:", np.percentile(dets[:, 4], [2, 5, 10, 25, 50]).round(0).tolist())
    print(" all dets: W percentiles 2/5/10/25/50:", np.percentile(dets[:, 6], [2, 5, 10, 25, 50]).round(0).tolist())
    # matched small spheres: dA vs true d
    ss = [(i, j) for i, (j, dist, iso) in enumerate(rows) if dist < 8 and iso and shape[j] == "sphere"]
    if ss:
        sd = np.array([pd[j] for i, j in ss]); sA = np.array([dets[i, 4] for i, j in ss])
        for lo, hi in ((0, 6), (6, 12), (12, 25), (25, 60)):
            mk = (sd >= lo) & (sd < hi)
            if mk.sum():
                print("  sphere d in [%d,%d): n %d median dA %.1f median dark %.1f" % (lo, hi, mk.sum(), np.median(sA[mk]),
                      np.median([dets[ss[k][0], 7] for k in np.nonzero(mk)[0]])))
    cc = [(i, j) for i, (j, dist, iso) in enumerate(rows) if dist < 10 and iso and shape[j] == "cube"]
    if cc:
        cd = np.array([pd[j] for i, j in cc]); cA = np.array([dets[i, 4] for i, j in cc])
        for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 200)):
            mk = (cd >= lo) & (cd < hi)
            if mk.sum():
                print("  cube d in [%d,%d): n %d median dA %.1f median asp %.2f" % (lo, hi, mk.sum(), np.median(cA[mk]),
                      np.median([dets[cc[k][0], 3] for k in np.nonzero(mk)[0]])))
    # how many wanted rods have an isolated clean detection
    wanted = [(j) for j in range(len(allp)) if d["params"]["size_nm"][0] <= D[j] <= d["params"]["size_nm"][1]
              and d["params"]["aspect"][0] <= (pL[j] / pd[j] if shape[j] == "rod" else 1.0) <= d["params"]["aspect"][1]]
    print(" wanted:", len(wanted))
