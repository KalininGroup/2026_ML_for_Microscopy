"""k2: offline. MgO cubes: measured eqd (skill = dA - e) vs true eqd, by true-size bin, seeds 344 and 390."""
import pickle
import sys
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
    # candidates within tol; pick closest
    j = dist.argmin(1); dm = dist.min(1)
    # number of detections within tol of each particle
    ncand = (dist <= tol[:, None]).sum(1)
    print("== seed", seed)
    bins = [20, 30, 40, 50, 60, 80, 120, 300]
    for a in ("MgO", "ZnO", "Au"):
        print(a)
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mm = inbox & (mat == a) & (td >= b0) & (td < b1)
            if mm.sum() < 3:
                continue
            hit = mm & (dm <= tol)
            d_ = det[j[hit], 2] - td[hit]
            multi = (ncand[mm] >= 2).mean()
            print("  true %3d-%3d n=%3d detected %.2f  meas-true mean %6.1f med %6.1f sd %5.1f  P(>1 cand) %.2f" % (
                b0, b1, mm.sum(), hit.sum() / mm.sum(), d_.mean() if hit.sum() else 0, np.median(d_) if hit.sum() else 0, d_.std() if hit.sum() else 0, multi))
