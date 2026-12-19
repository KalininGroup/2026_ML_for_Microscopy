"""offline: find image<->truth similarity transform on tile 0 (rotation, flips, offset), then per-tile recall/false alarms."""
import importlib.util, json, sys, os
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from ana1 import mod, load, NP, LAB


def find_transform(det_yx, tvec):
    """det_yx: (n,2) detected (row,col) in tile; tvec: (m,2) truth (x,y)/px. Returns best (D, theta, offset, score)."""
    best = None
    for swap in (0, 1):
        for s1 in (1, -1):
            for s2 in (1, -1):
                T = tvec[:, ::-1] if swap else tvec
                T = T * np.array([s1, s2])
                for th in np.arange(-15, 15.01, 0.5):
                    c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
                    Rm = np.array([[c, -s], [s, c]])
                    TT = T @ Rm.T
                    dd = (TT[None, :, :] - det_yx[:, None, :]).reshape(-1, 2)
                    H, ye, xe = np.histogram2d(dd[:, 0], dd[:, 1], bins=[np.arange(-1500, 1501, 3), np.arange(-1500, 1501, 3)])
                    H = ndi.uniform_filter(H, 3)
                    i, j = np.unravel_index(np.argmax(H), H.shape)
                    if best is None or H[i, j] > best[0]:
                        best = (H[i, j], swap, s1, s2, th, (ye[i] + 1.5, xe[j] + 1.5))
    return best


if __name__ == "__main__":
    for seed in [int(s) for s in sys.argv[1:]]:
        tiles, meta = load(seed)
        a = tiles[0]
        hp, valid = mod._prep(a)
        pd, pb = mod._detect(a, valid)
        det = pd[pd[:, 2] >= 5.0][:, :2] - NP / 2
        px = meta["out"]["px_nm"]
        x0, y0, x1, y1 = meta["params"]["region_nm"]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        tvec = np.array([[(p["x_nm"] - cx) / px, (p["y_nm"] - cy) / px] for p in meta["particles"]])
        # restrict truth to a generous window around tile 0
        ok = (np.abs(tvec[:, 0]) < 1100) & (np.abs(tvec[:, 1]) < 1100)
        b = find_transform(det, tvec[ok])
        print("seed", seed, "ndet", len(det), "ntruth_win", int(ok.sum()), "best peak", b[0], "swap,s1,s2", b[1:4], "theta", b[4], "offset", b[5])
