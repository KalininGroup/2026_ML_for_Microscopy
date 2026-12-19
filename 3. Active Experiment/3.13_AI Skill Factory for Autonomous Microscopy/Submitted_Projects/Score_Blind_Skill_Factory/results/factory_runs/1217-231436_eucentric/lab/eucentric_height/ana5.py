import math, json, sys
import numpy as np
from scipy.ndimage import gaussian_filter
D = "results/factory_runs/1217-231436_eucentric/lab/eucentric_height/"
data = np.load(D + "data5.npz")
meta = json.load(open(D + "data5_meta.json"))


def prep(x, mode):
    x = x.astype(float)
    if mode == "bp":
        x = gaussian_filter(x, 1.5) - gaussian_filter(x, 12.0)
    else:
        x = x - x.mean()
    w = np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
    return x * w


def xcorr(a, b, mode):
    pa, pb = prep(a, mode), prep(b, mode)
    c = np.fft.ifft2(np.conj(np.fft.fft2(pa)) * np.fft.fft2(pb)).real
    c = np.fft.fftshift(c)
    n = c.shape[0]
    k = np.unravel_index(np.argmax(c), c.shape)
    out = []
    for ax in (0, 1):
        idx = list(k)
        idx[ax] = k[ax] - 1
        y0 = c[tuple(idx)]
        idx[ax] = k[ax] + 1
        y2 = c[tuple(idx)] if k[ax] + 1 < n else y0
        y1 = c[k]
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        out.append(k[ax] + d - n // 2)
    mask = np.ones(c.shape, bool)
    mask[max(k[0] - 6, 0):k[0] + 7, max(k[1] - 6, 0):k[1] + 7] = False
    rest = c[mask]
    psr = (c[k] - rest.mean()) / (rest.std() + 1e-12)
    # second peak ratio
    r2 = np.where(mask, c, -1e30).max()
    return np.array(out), psr, c[k] / (r2 + 1e-12)


mode = sys.argv[1] if len(sys.argv) > 1 else "raw"
print("mode", mode)
for r in meta:
    key = "s%d_e%.1f_a%.2f_n%d_t%.2f_" % (r["seed"], r["e"], r["alpha"], r["n"], r["t"])
    a, b = data[key + "m"], data[key + "p"]
    sd = math.sin(math.radians(r["ang_p"])) - math.sin(math.radians(r["ang_m"]))
    px = r["px"]
    s, psr, ratio = xcorr(a, b, mode)
    e_est = -s[1] * px * 1e6 / sd
    exp_sx = -r["e"] * sd / (px * 1e6)
    flag = "OK " if abs(e_est - r["e"]) < max(0.3, 0.03 * abs(r["e"])) else "BAD"
    print("%s seed%d e=%8.2f a=%.2f n=%d t=%.1f  Sx=%8.2f exp=%8.2f e_est=%8.2f err=%7.3f psr=%6.1f ratio=%5.2f Sy/Sx=%.3f" % (
        flag, r["seed"], r["e"], r["alpha"], r["n"], r["t"], s[1], exp_sx, e_est, e_est - r["e"], psr, ratio, s[0] / s[1] if abs(s[1]) > 1 else float('nan')))
