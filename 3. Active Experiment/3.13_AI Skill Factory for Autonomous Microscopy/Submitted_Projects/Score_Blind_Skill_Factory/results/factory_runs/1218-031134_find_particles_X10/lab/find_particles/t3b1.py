import importlib.util, math, sys
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
SK = "results/factory_runs/1218-031134_find_particles_X10/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("skill_try3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 270
d = np.load(LAB + "t3rec_seed%d.npz" % seed)
imgs, pix, cen = d["imgs"], d["pix"], d["centres"]
print(imgs.shape, pix[0], d["texp"][0])
fb = max(1, int(round(5.0 / pix[0])))


def feat_old(a):
    return mod._regmap(mod._binned(a.astype(float), fb), pix[0] * fb)


def feat_bp(a, s1=1.0, s2=6.0, taper=True):
    b = mod._binned(a.astype(float), fb)
    bg = ndi.gaussian_filter(b, 15, mode="nearest")
    c = b / bg - 1
    bp = ndi.gaussian_filter(c, s1) - ndi.gaussian_filter(c, s2)
    s = 1.4826 * np.median(np.abs(bp - np.median(bp)))
    f = np.clip(-bp / s - 1.5, 0, 10)
    if taper:
        h, w = f.shape
        t = np.hanning(h) ** 0.25
        f = f * np.outer(t, t)
    return f


def top_peaks(ref, mov, k=4, **kw):
    # reuse _ncc with progressively excluded areas: do by calling with rmin/rmax windows
    res = []
    dx, dy, sc = mod._ncc(ref, mov, **kw)
    return dx, dy, sc


pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
for name, F in (("old", feat_old), ("bp", feat_bp)):
    fs = [F(im) for im in imgs]
    print("feature", name, "mean/max", fs[0].mean(), fs[0].max())
    for i, j in pairs:
        tc = np.array(cen[j]) - np.array(cen[i])   # true centre shift nm
        mag = math.hypot(*tc) / pix[0] / fb
        # unconstrained
        dx, dy, sc = mod._ncc(fs[i], fs[j])
        # constrained to the annulus around the true magnitude (+-30 %)
        dx2, dy2, sc2 = mod._ncc(fs[i], fs[j], 0.7 * mag, 1.3 * mag)
        print(name, (i, j), "true |shift| px(binned) %.1f" % mag, "free: (%.1f, %.1f) sc %.3f" % (dx, dy, sc),
              "annulus: (%.1f, %.1f) |%.1f| sc %.3f" % (dx2, dy2, math.hypot(dx2, dy2), sc2))
