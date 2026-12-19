"""Recover quantitative panels (topography, PFM amplitude, PFM phase) from the rendered GIFs by inverting the
colour bars. The raw .ibw archives are not in the package, so this is lossy (colour-bar quantisation, GIF palette)."""
import sys, os, numpy as np, imageio.v2 as im
from scipy.spatial import cKDTree
SER = sys.argv[1:] or ["CC", "DD", "HH"]
os.makedirs("cache", exist_ok=True)
# axes boxes in the 1100x540 frame (measured on frame 0 of the CC gif): x0,x1 of the three image panels, shared y0,y1; colour-bar columns
PAN = {"topo": (60, 310), "amp": (415, 665), "phase": (770, 1020)}
CB = {"topo": 324, "amp": 678, "phase": 1033}
Y0, Y1 = 76, 326
RANGE = {"phase": (-90.0, 270.0), "amp": (1.6, 40.5)}   # from the tick labels (phase deg, amplitude pm); topography kept as 0..1 (nm range differs by frame)
for s in SER:
    r = im.get_reader(f"2_1/output/PZT_{s}_series.gif"); n = r.get_length()
    f0 = r.get_data(0)
    out = {k: np.zeros((n, Y1 - Y0, 250), np.float32) for k in PAN}
    luts = {}
    for k, cx in CB.items():
        col = f0[Y0:Y1, cx - 2:cx + 3].mean(1)               # top = max, bottom = min
        luts[k] = (cKDTree(col), np.linspace(1.0, 0.0, Y1 - Y0))
    for i in range(n):
        fr = r.get_data(i)
        for k, (xa, xb) in PAN.items():
            crop = fr[Y0:Y1, xa:xb].reshape(-1, 3).astype(float)
            d, idx = luts[k][0].query(crop)
            out[k][i] = luts[k][1][idx].reshape(Y1 - Y0, xb - xa)
        if i % 20 == 0: print(s, i, "/", n, flush=True)
    lo, hi = RANGE["phase"]; ph = lo + (hi - lo) * out["phase"]
    lo, hi = {"HH": (1.9, 15.2)}.get(s, RANGE["amp"]); am = lo + (hi - lo) * out["amp"]
    np.savez_compressed(f"cache/pfm_{s}.npz", phase=ph.astype(np.float32), amp=am.astype(np.float32), topo=out["topo"])
    print(s, "saved", ph.shape, "phase range", ph.min(), ph.max(), "amp", am.min(), am.max())
