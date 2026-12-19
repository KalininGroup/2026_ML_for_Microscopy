"""Rod width / length bias of the measured second-moment W, L against the true rod d, l (old try1 detections)."""
import pickle
import sys

import numpy as np

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
for SEED in [int(s) for s in sys.argv[1:]]:
    d = pickle.load(open(LAB + "l6b_s%d.pkl" % SEED, "rb"))
    ox, oy = d["ox"], d["oy"]
    det = np.array(d["res"]["detections"])  # x, y, eqd, a, de, dA, L, W, dark
    h = d["res"]["halo_nm_on_diameter"]
    rows = []
    for p in d["particles"]:
        s = p["size"]
        if "L" not in s:
            continue
        dd = np.hypot(det[:, 0] - (p["x"] - ox), det[:, 1] - (p["y"] - oy))
        j = int(np.argmin(dd))
        D = p["D"]
        if dd[j] <= 0.5 * D + 5 and det[j, 3] > 1.6 and det[j, 4] > 10:
            rows.append((s["d"], s["L"], det[j, 6], det[j, 7], det[j, 2], D))
    r = np.array(rows)
    print("seed", SEED, "rod hits (elongated branch):", len(r), "halo h", round(h, 1))
    td, tl, L, W = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    print("  true d median %.1f, true l median %.1f" % (np.median(td), np.median(tl)))
    print("  W meas - 1.155 d_true: median %.1f   (W - h)/1.155 - d_true: median %.1f   W/1.155 - h - d_true: median %.1f" % (
        np.median(W - 1.155 * td), np.median((W - h) / 1.155 - td), np.median(W / 1.155 - h - td)))
    print("  L meas - 1.155 l_true: median %.1f   L - h - l_true: median %.1f   (L - h)/1.155 - l_true: median %.1f" % (
        np.median(L - 1.155 * tl), np.median(L - h - tl), np.median((L - h) / 1.155 - tl)))
    # linear fits W = a d + b ; L = a l + b
    a, b = np.polyfit(td, W, 1); print("  fit W = %.2f d + %.1f" % (a, b))
    a, b = np.polyfit(tl, L, 1); print("  fit L = %.2f l + %.1f" % (a, b))
    # candidate corrections: d = (W - hw)/1.155, l = L - h ; resulting eqd / true D and aspect
    for name, dd_, ll_ in (("old d=W/1.155-h, l=L-h", W / 1.155 - h, L - h),
                           ("d=(W-h)/1.155, l=L-h", (W - h) / 1.155, L - h),
                           ("d=(W-h)/1.155, l=(L-h)/1.155", (W - h) / 1.155, (L - h) / 1.155),
                           ("d=(W-h)/1.155, l=L/1.155-h", (W - h) / 1.155, L / 1.155 - h)):
        dd_ = np.maximum(dd_, 3.0); ll_ = np.maximum(ll_, dd_)
        e = (1.5 * dd_ ** 2 * ll_) ** (1 / 3)
        print("  %-32s eqd/D median %.2f (q25 %.2f q75 %.2f) | est aspect median %.2f vs true %.2f" % (
            name, np.median(e / r[:, 5]), np.percentile(e / r[:, 5], 25), np.percentile(e / r[:, 5], 75),
            np.median(ll_ / dd_), np.median(tl / td)))
