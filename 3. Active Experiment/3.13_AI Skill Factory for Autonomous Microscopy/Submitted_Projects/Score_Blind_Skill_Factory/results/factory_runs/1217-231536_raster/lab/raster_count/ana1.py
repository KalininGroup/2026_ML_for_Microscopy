"""offline: match detected peaks to truth particles; recall vs diameter, false alarms vs threshold."""
import importlib.util, json, sys, os
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1217-231536_raster/lab/raster_count"
SKILL = "<repo>/results/factory_runs/1217-231536_raster/round1/raster_count/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
NP = 1024


def load(seed):
    z = np.load(os.path.join(LAB, "tiles_%d.npz" % seed))
    meta = json.load(open(os.path.join(LAB, "meta_%d.json" % seed)))
    return z["tiles"].astype(np.float64), meta


def layout(meta):
    order = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    pos = {(0, 0): (0.0, 0.0)}
    prev = (0, 0)
    for idx, s, conf in meta["out"]["tiles"]:
        idx = tuple(idx)
        pos[idx] = (pos[prev][0] + s[0], pos[prev][1] + s[1])
        prev = idx
    return order, pos


def mosaic_peaks(tiles, meta, detect, kmin):
    order, pos = layout(meta)
    px = meta["out"]["px_nm"]
    x0, y0, x1, y1 = meta["params"]["region_nm"]
    R = 0.5 * max(x1 - x0, y1 - y0) / px
    centres = {k: (pos[k][0] + NP / 2, pos[k][1] + NP / 2) for k in order}
    res = []
    for i, k in enumerate(order):
        a = tiles[i]
        hp, valid = mod._prep(a)
        pd, pb = detect(a, valid)
        for sgn, arr in ((1, pd), (-1, pb)):
            if not len(arr):
                continue
            gy = arr[:, 0] + pos[k][0]; gx = arr[:, 1] + pos[k][1]
            keep = (gy >= NP / 2 - R) & (gy < NP / 2 + R) & (gx >= NP / 2 - R) & (gx < NP / 2 + R)
            dd = np.stack([np.maximum(np.abs(gy - c[0]), np.abs(gx - c[1])) for c in centres.values()], 0)
            own = (np.argmin(dd, 0) == i)
            m_ = keep & own & (arr[:, 2] >= kmin)
            for y, x, z in zip(gy[m_], gx[m_], arr[m_, 2]):
                res.append((sgn, y, x, z))
    return np.array(res), px, R


def match_truth(peaks, meta, px, tol=3.0):
    """find the offset (nm) between mosaic frame and stage frame by peak-pair histogram, then match."""
    x0, y0, x1, y1 = meta["params"]["region_nm"]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    P = meta["particles"]
    tx = np.array([(p["x_nm"] - cx) / px for p in P]); ty = np.array([(p["y_nm"] - cy) / px for p in P])
    d = np.array([p["equivalent_diameter_nm"] for p in P])
    dk = peaks[(peaks[:, 0] == 1) & (peaks[:, 3] >= 4.5)]
    gy = dk[:, 1] - NP / 2; gx = dk[:, 2] - NP / 2
    best = None
    for swap in (0, 1):
        for s1 in (1, -1):
            for s2 in (1, -1):
                a_, b_ = (tx, ty) if not swap else (ty, tx)
                a_, b_ = s1 * a_, s2 * b_      # truth in image (row, col) axes up to an offset
                dy = (a_[None, :] - gy[:, None]).ravel(); dx = (b_[None, :] - gx[:, None]).ravel()
                H, ye, xe = np.histogram2d(dy, dx, bins=[np.arange(-1200, 1201, 2), np.arange(-1200, 1201, 2)])
                H = ndi.uniform_filter(H, 3)
                i, j = np.unravel_index(np.argmax(H), H.shape)
                if best is None or H[i, j] > best[0]:
                    best = (H[i, j], swap, s1, s2, ye[i] + 1, xe[j] + 1, a_, b_)
    _, swap, s1, s2, oy, ox, a_, b_ = best
    for _ in range(3):
        ddy = a_[None, :] - gy[:, None] - oy; ddx = b_[None, :] - gx[:, None] - ox
        mm = (np.abs(ddy) < 3) & (np.abs(ddx) < 3)
        if mm.sum():
            oy += ddy[mm].mean(); ox += ddx[mm].mean()
    print("   transform swap=%d s1=%d s2=%d peak=%.0f" % (swap, s1, s2, best[0]))
    return (oy, ox), (a_, b_, d)


def evaluate(peaks, off, truth, thr, sign=1, tol=3.0):
    a_, b_, d = truth
    oy, ox = off
    sel = peaks[(peaks[:, 0] == sign) & (peaks[:, 3] >= thr)]
    py = sel[:, 1] - NP / 2; px_ = sel[:, 2] - NP / 2
    dist = np.hypot(py[:, None] - (a_ - oy)[None, :], px_[:, None] - (b_ - ox)[None, :])
    near = dist.min(1) < tol
    hit = (dist < tol).any(0)
    return len(sel), int(near.sum()), hit, d


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]]
    for seed in seeds:
        tiles, meta = load(seed)
        peaks, px, R = mosaic_peaks(tiles, meta, mod._detect, 3.5)
        off, truth = match_truth(peaks, meta, px)
        print("seed", seed, "offset px", np.round(off, 1), "ntruth", len(truth[2]))
        for thr in (3.5, 4.0, 4.5, 5.0, 6.0):
            n, nt, hit, d = evaluate(peaks, off, truth, thr)
            nb, _, _, _ = evaluate(peaks, off, truth, thr, sign=-1)
            rec = hit.mean()
            bins = [(0, 6), (6, 8), (8, 10), (10, 30)]
            br = ["%.2f" % hit[(d >= a) & (d < b)].mean() for a, b in bins]
            print("  thr %.1f dark %d (matched %d, unmatched %d) bright %d recall %.2f by diam %s" % (thr, n, nt, n - nt, nb, rec, br))
