import pickle, math
import numpy as np
LAB = "results/factory_runs/1218-051518_find_particles_X17/lab/find_particles/"
out = pickle.load(open(LAB + "exp1_430_440_226_407.pkl", "rb"))
for seed in (430, 440, 226):
    o = out[seed]
    P = o["params"]; lo, hi = P["size_nm"]
    ps = o["particles"]; det = o["det"]; ox, oy = o["ox"], o["oy"]
    dx = det[:, 0] + ox; dy = det[:, 1] + oy
    rows = []
    for p in ps:
        if "L" not in p["size"]:
            continue
        if not (0.6 * lo <= p["D"] <= 1.4 * hi):
            continue
        r = np.hypot(dx - p["x"], dy - p["y"])
        j = int(np.argmin(r))
        if r[j] > 0.5 * p["D"] + 5:
            continue
        # det cols: 2 eqd, 3 a, 4 de, 5 area, 6 l, 7 w, 8 fill, 9 depth
        rows.append((p["size"]["d"], p["size"]["L"], p["D"], det[j, 6], det[j, 7], det[j, 8], det[j, 5], det[j, 3]))
    R = np.array(rows)
    d, L, D, l, w, fill, area, a = R.T
    print("seed", seed, "n rods", len(R))
    print(" w/d  q10,50,90", np.round(np.percentile(w / d, [10, 50, 90]), 2), " by d bins:")
    for lo_, hi_ in ((0, 15), (15, 25), (25, 40), (40, 80)):
        s = (d >= lo_) & (d < hi_)
        if s.sum() > 3:
            print("   d in [%d,%d) n=%d  w/d med %.2f  l/L med %.2f  l/L q10,q90 %s  fill med %.2f" % (lo_, hi_, s.sum(), np.median(w[s] / d[s]), np.median(l[s] / L[s]), np.round(np.percentile(l[s] / L[s], [10, 90]), 2), np.median(fill[s])))
    # measured D if the aspect were known to be 5 (twin only; only to see how much comes from l)
    Dw = (1.5 * w ** 2 * (l / 0.866)) ** (1 / 3)
    print(" D_meas/D_true med %.2f  q10,q90 %s" % (np.median(Dw / D), np.round(np.percentile(Dw / D, [10, 90]), 2)))
    # D from w only with true aspect (to see width-limited accuracy)
    Dw5 = w * (1.5 * 5) ** (1 / 3)
    print(" D_from_w_only(aspect 5)/D_true med %.2f q10,q90 %s" % (np.median(Dw5 / D), np.round(np.percentile(Dw5 / D, [10, 90]), 2)))
    # distribution of true rod aspect and d
    print(" true aspect values", np.unique(np.round(L / d, 2))[:6])
    # population histogram of rods D (steepness)
    Dall = np.array([p["D"] for p in ps if "L" in p["size"]])
    print(" rod D histogram (10,20,..):", np.histogram(Dall, bins=[0, 10, 20, 30, 40, 60, 80, 120, 200, 1000])[0])
