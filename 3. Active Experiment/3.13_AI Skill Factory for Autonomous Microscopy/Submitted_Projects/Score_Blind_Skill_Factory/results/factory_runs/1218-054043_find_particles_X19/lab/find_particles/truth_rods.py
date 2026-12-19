"""Ground-truth look (development only): size distribution of wanted rods for the 40-120 nm / aspect>=3 query."""
import numpy as np
from factory.twin import bench
sk = bench()
for (x0, y0) in ((0, 0), (-1300, 1700)):
    ps = sk._particles("MgO_Au_ZnO_powder", x0 - 3000, y0 - 3000, x0 + 3000, y0 + 3000)
    rods = [p for p in ps if "L" in p["size_nm"]]
    print("centre", x0, y0, "n particles", len(ps), "rods", len(rods))
    for (lo, hi) in ((40, 120), (20, 60), (10, 30)):
        w = [p for p in rods if lo <= p["equivalent_diameter_nm"] <= hi and sk._aspect(p) >= 3]
        L = np.array([p["size_nm"]["L"] for p in w]); d = np.array([p["size_nm"]["d"] for p in w])
        a = L / d
        print("  query", lo, hi, "n", len(w), "L pct 10/50/90/max", np.percentile(L, [10, 50, 90, 100]).round(0),
              "d pct", np.percentile(d, [10, 50, 90, 100]).round(0), "aspect pct", np.percentile(a, [10, 50, 90, 100]).round(1),
              "frac L>max(300,3hi)", np.mean(L > max(300, 3 * hi)).round(3), "frac L>600", np.mean(L > 600).round(3))
        # distribution of D relative to the window and aspect near 3
        D = np.array([p["equivalent_diameter_nm"] for p in w])
        print("     frac aspect<4", np.mean(a < 4).round(2), "frac d<12 nm", np.mean(d < 12).round(2), "D pct", np.percentile(D, [10, 50, 90]).round(0))
    # all rods: aspect distribution + pairs
    L = np.array([p["size_nm"]["L"] for p in rods]); d = np.array([p["size_nm"]["d"] for p in rods])
    print("  all rods: L pct", np.percentile(L, [10, 50, 90, 99]).round(0), "d pct", np.percentile(d, [10, 50, 90, 99]).round(0))
    print("  populations", {k: sum(1 for p in ps if p["population"] == k) for k in set(p["population"] for p in ps)})
    # for the 40-120 wanted rods: nearest neighbour (any particle) distance vs rod half-length -> touching?
    from scipy.spatial import cKDTree
    P = np.array([[p["x_nm"], p["y_nm"]] for p in ps]); tr = cKDTree(P)
    w = [p for p in rods if 40 <= p["equivalent_diameter_nm"] <= 120 and sk._aspect(p) >= 3]
    nn = []
    for p in w:
        dd, ii = tr.query([p["x_nm"], p["y_nm"]], k=2)
        nn.append((dd[1], p["size_nm"]["L"]))
    nn = np.array(nn)
    print("  wanted rods with a neighbour closer than 0.6 L:", np.mean(nn[:, 0] < 0.6 * nn[:, 1]).round(2), " than 0.4 L:", np.mean(nn[:, 0] < 0.4 * nn[:, 1]).round(2))
