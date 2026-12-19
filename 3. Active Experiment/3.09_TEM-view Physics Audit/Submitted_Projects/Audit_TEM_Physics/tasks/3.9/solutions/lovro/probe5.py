"""3.9 test 2: equal-thickness controls at moved positions, under a protocol fixed before running.
TEM-view has no stage shift, so columns are moved instead by small changes of the field of view (5.00, 5.05, 5.10,
5.20 nm): each column lands on a different pixel phase and a different place in the frame.
Protocol (fixed; nothing below is tuned on the output):
  * STEM HAADF, corrector on, 22 mrad, 224 px frames; SrTiO3 [001] and Si [110] at 10 nm and 40 nm.
  * "Equal columns" = the brightest column family: local maxima (7 px window) above 50 % of the frame maximum,
    at least 6 px from the frame edge.
  * For each column: peak value, and integrated intensity = sum over a disc of radius 0.06 nm (in px from the fov)
    minus the frame's 5th percentile x disc area.
  * Spread: coefficient of variation and max/min - 1 over the columns of one frame.
  * Position dependence: least-squares plane I = a + b x + c y over the columns; report the change across the field
    (|b|, |c| x field width / a, in %), and the left-half vs right-half mean difference (%).
  * Control limit: 5 % (the review's).
Run: python probe5.py   -> f_equal.json  (~2 min, TEM-view only)"""
from env import *
import temview_kit as tk, numpy as np, json
from scipy import ndimage as ndi

tem = tk.connect()
out = []
for sp in ("sto", "si"):
    for t in (10, 40):
        for fov in (5.0, 5.05, 5.1, 5.2):
            tem.set(mode="stem", corrector=True, fov_nm=fov, convergence_mrad=22, detector="haadf", specimen=sp, thickness_nm=t)
            I = tem.acquire().arrays["image"].astype(float); n = I.shape[0]; px = fov / n
            pk = (I == ndi.maximum_filter(I, 7)) & (I > 0.5 * I.max())
            pk[:6] = pk[-6:] = False; pk[:, :6] = pk[:, -6:] = False
            ys, xs = np.nonzero(pk)
            r = 0.06 / px; yy, xx = np.mgrid[:n, :n]; bg = np.percentile(I, 5)
            integ = []
            for y, x in zip(ys, xs):
                m = (yy - y) ** 2 + (xx - x) ** 2 <= r * r
                integ.append(I[m].sum() - bg * m.sum())
            integ = np.array(integ); peak = I[ys, xs]
            row = dict(specimen=sp, thickness_nm=t, fov_nm=fov, n_columns=int(len(ys)), disc_px=round(r, 2))
            for name, v in (("peak", peak), ("integrated", integ)):
                A = np.c_[np.ones(len(v)), xs, ys]; c, *_ = np.linalg.lstsq(A, v, rcond=None)
                left = v[xs < n / 2].mean(); right = v[xs >= n / 2].mean()
                row[name] = dict(cv_pct=round(100 * v.std() / v.mean(), 3), maxmin_pct=round(100 * (v.max() / v.min() - 1), 3),
                                 grad_x_pct=round(100 * c[1] * n / c[0], 3), grad_y_pct=round(100 * c[2] * n / c[0], 3),
                                 left_right_pct=round(100 * (left - right) / v.mean(), 3))
            out.append(row)
            print(sp, t, fov, row["n_columns"], "peak", row["peak"], "integ", row["integrated"], flush=True)
json.dump(out, open("f_equal.json", "w"), indent=1)
