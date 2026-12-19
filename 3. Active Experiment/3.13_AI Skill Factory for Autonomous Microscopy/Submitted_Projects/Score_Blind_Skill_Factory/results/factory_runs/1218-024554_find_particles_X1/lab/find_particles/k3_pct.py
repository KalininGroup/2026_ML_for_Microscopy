"""k3: offline. Percentiles of (measured - true) eqd for MgO cubes; and what a wanted-but-missed / over-sized look like."""
import pickle
import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
for seed in (344, 390):
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    ox, oy = r["truth"]["offset_nm"]
    det = np.array(r["out"]["detections"])
    P = r["particles"]
    tx = np.array([p["x_nm"] - ox for p in P]); ty = np.array([p["y_nm"] - oy for p in P])
    td = np.array([float(p["equivalent_diameter_nm"]) for p in P])
    mat = np.array([p["material"] for p in P])
    cx, cy = r["truth"]["centre_nm"]
    inbox = (abs(tx - cx) <= 3000) & (abs(ty - cy) <= 3000)
    dist = np.hypot(det[:, 0][None, :] - tx[:, None], det[:, 1][None, :] - ty[:, None])
    tol = 0.5 * td + 5
    j = dist.argmin(1); dm = dist.min(1)
    # distance to nearest OTHER true particle
    dd = np.hypot(tx[:, None] - tx[None, :], ty[:, None] - ty[None, :]); np.fill_diagonal(dd, 1e9)
    nn = dd.min(1)
    print("== seed", seed)
    for b0, b1 in ((30, 40), (40, 60)):
        mm = inbox & (mat == "MgO") & (td >= b0) & (td < b1) & (dm <= tol)
        d_ = det[j[mm], 2] - td[mm]
        print("true %d-%d n=%d pct 5/10/25/50/75/90/95:" % (b0, b1, mm.sum()), np.round(np.percentile(d_, [5, 10, 25, 50, 75, 90, 95]), 1))
        big = mm.copy(); big[mm] = d_ > 15
        small = mm.copy(); small[mm] = d_ < -15
        print("   frac err>+15: %.2f   err<-15: %.2f ; |err|<8: %.2f" % (big.sum() / mm.sum(), small.sum() / mm.sum(), (abs(d_) < 8).mean()))
        # is the big error related to a neighbour within 120 nm?
        print("   nearest-neighbour distance (nm) median: big %.0f  ok %.0f" % (np.median(nn[big]) if big.sum() else -1, np.median(nn[mm & ~big & ~small]) if (mm & ~big & ~small).sum() else -1))
        print("   aspect of detection: big %s ok %s" % (np.round(np.percentile(det[j[big], 3], [25, 50, 75]), 2) if big.sum() else None,
                                                     np.round(np.percentile(det[j[mm & ~big & ~small], 3], [25, 50, 75]), 2)))
