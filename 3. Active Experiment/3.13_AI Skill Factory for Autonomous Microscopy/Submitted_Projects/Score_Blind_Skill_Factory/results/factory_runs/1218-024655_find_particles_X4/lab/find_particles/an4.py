import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"


def prep(d):
    bg = ndi.gaussian_filter(d.astype(float), 40)
    return d / np.maximum(bg, 1e-9) - 1.0


def m_lag(d, lag=3, s2=8.0):
    x = prep(d); r = x - ndi.gaussian_filter(x, s2)
    r = r[20:-20, 20:-20]
    return float(0.5 * (np.mean(r[:, :-lag] * r[:, lag:]) + np.mean(r[:-lag, :] * r[lag:, :])))


def peak_top(offs, v, k=5):
    v = np.array(v, float)
    i = int(np.argmax(v))
    lo = max(0, min(i - k // 2, len(v) - k)); sl = slice(lo, lo + k)
    a, b, c = np.polyfit(offs[sl], v[sl], 2)
    if a >= 0:
        return float(offs[i]), False
    x = -b / (2 * a)
    return float(np.clip(x, offs[sl].min(), offs[sl].max())), bool(offs[sl].min() < x < offs[sl].max())


def peak_centroid(offs, v):
    v = np.array(v, float); v = v - v.min()
    w = np.where(v > 0.5 * v.max(), v - 0.5 * v.max(), 0)
    return float((w * offs).sum() / w.sum())


for tag in ("e03", "e10"):
    print("exposure", tag)
    for seed in (432, 86, 329):
        z = np.load(LAB + "focus_%d.npz" % seed)
        offs = z["offs"].astype(float); tf = float(z["true_focus_um"]); st = z[tag]
        line = []
        for lag in (2, 3, 4, 6):
            v = [m_lag(d, lag) for d in st]
            # 9-pt, 7-pt (-3..3)
            p9 = peak_top(offs, v, 5)[0]
            sel = (offs >= -3) & (offs <= 3)
            p7 = peak_top(offs[sel], np.array(v)[sel], 5)[0]
            cen = peak_centroid(offs, v)
            line.append("lag%d: top5 %.2f (7pt %.2f) cen %.2f" % (lag, p9, p7, cen))
        print(" seed", seed, "true %.2f |" % tf, " | ".join(line))
        if seed == 329:
            v = [m_lag(d, 3) for d in st]
            print("   329 lag3", np.round(np.array(v) / max(v), 3))
