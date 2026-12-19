import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"


def prep(d):
    bg = ndi.gaussian_filter(d.astype(float), 40)
    return d / np.maximum(bg, 1e-9) - 1.0


def m_var(d, s1=1.0, s2=8.0):
    x = prep(d); s = ndi.gaussian_filter(x, s1); r = s - ndi.gaussian_filter(s, s2)
    return float(np.var(r[20:-20, 20:-20]))


def m_lag(d, lag=3, s2=8.0):
    x = prep(d); r = x - ndi.gaussian_filter(x, s2)
    r = r[20:-20, 20:-20]
    c = 0.5 * (np.mean(r[:, :-lag] * r[:, lag:]) + np.mean(r[:-lag, :] * r[lag:, :]))
    return float(c)


def vertex(offs, v, mode="quad"):
    v = np.array(v, float)
    a, b, c = np.polyfit(offs, v / v.max(), 2)
    return (-b / (2 * a) if a > 0 else np.nan)


def vertex_sym(offs, v):
    """centre of the symmetric V: choose f0 minimising || v(f0+o) - v(f0-o) || using interpolation"""
    v = np.array(v, float)
    best = None
    grid = np.linspace(offs.min() + 1, offs.max() - 1, 161)
    for f0 in grid:
        err = 0; k = 0
        for o in np.arange(0.5, min(f0 - offs.min(), offs.max() - f0) + 1e-9, 0.5):
            a = np.interp(f0 + o, offs, v); b = np.interp(f0 - o, offs, v)
            err += (a - b) ** 2; k += 1
        if k and (best is None or err / k < best[0]):
            best = (err / k, f0)
    return best[1]


for tag in ("e03", "e10"):
    print("exposure", tag)
    for seed in (432, 86, 329):
        z = np.load(LAB + "focus_%d.npz" % seed)
        offs = z["offs"].astype(float); tf = float(z["true_focus_um"]); st = z[tag]
        res = {}
        metrics = {"var1-8": lambda d: m_var(d, 1.0, 8.0), "var2-10": lambda d: m_var(d, 2.0, 10.0),
                   "var3-12": lambda d: m_var(d, 3.0, 12.0), "lag3": lambda d: m_lag(d, 3), "lag2": lambda d: m_lag(d, 2),
                   "lag5": lambda d: m_lag(d, 5)}
        line = []
        for name, f in metrics.items():
            v = [f(d) for d in st]
            res[name] = v
            line.append("%s: quad %.2f minpt %.1f" % (name, vertex(offs, v), offs[int(np.argmin(v))]))
        print(" seed", seed, "true", round(tf, 2), " | ", " | ".join(line))
        if seed == 432 or seed == 86:
            for name in ("var2-10", "lag3"):
                print("   ", name, np.round(np.array(res[name]) / max(res[name]), 3))
