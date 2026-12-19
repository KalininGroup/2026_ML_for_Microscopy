"""Depth from focus on a cached stack: focus measure per pixel (windowed), sub-frame peak, compare with truth."""
import sys, numpy as np
from scipy.ndimage import uniform_filter, gaussian_filter, laplace, median_filter
def focus_measure(f, sig=1.0, win=15):
    f = f.astype(np.float32)
    g = gaussian_filter(f, sig)
    lap = laplace(g)
    # local energy of the Laplacian, normalised by local mean (gain-free)
    return uniform_filter(lap * lap, win) / (uniform_filter(g, win) ** 2 + 1.0)
def depth(stack, wds, sig=1.0, win=15, fit="gauss"):
    F = np.array([focus_measure(f, sig, win) for f in stack])          # (n, H, W)
    n = len(F)
    k = np.argmax(F, 0)
    kc = np.clip(k, 1, n - 2)
    take = lambda j: np.take_along_axis(F, j[None], 0)[0]
    y0, y1, y2 = take(kc - 1), take(kc), take(kc + 1)
    if fit == "gauss":
        y0, y1, y2 = np.log(y0 + 1e-12), np.log(y1 + 1e-12), np.log(y2 + 1e-12)
    den = y0 - 2 * y1 + y2
    off = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1), 0.0)
    off = np.clip(off, -0.5, 0.5)
    step = wds[1] - wds[0]
    wd = wds[kc] + off * step
    conf = F.max(0) / (np.median(F, 0) + 1e-12)
    return wd, k, conf
if __name__ == "__main__":
    d = np.load(sys.argv[1]); st, wds, WD0 = d["stack"], d["wds"], float(d["WD0"])
    htrue = -(d["wd_true"] - d["wd_offset"] - WD0) * 1e6
    for sig, win in [(1.0, 15), (1.0, 31), (1.5, 31), (1.0, 63), (2.0, 63)]:
        for fit in ("parab", "gauss"):
            wd, k, conf = depth(st, wds, sig, win, fit)
            h = -(wd - WD0) * 1e6
            for post in ("none", "med15"):
                hh = median_filter(h, 15) if post == "med15" else h
                e = hh - htrue; e -= e.mean()
                print(f"sig {sig} win {win} {fit:5s} {post:5s} rms {np.sqrt((e**2).mean())*1e3:.0f} nm  p90 {np.percentile(np.abs(e),90)*1e3:.0f}")
