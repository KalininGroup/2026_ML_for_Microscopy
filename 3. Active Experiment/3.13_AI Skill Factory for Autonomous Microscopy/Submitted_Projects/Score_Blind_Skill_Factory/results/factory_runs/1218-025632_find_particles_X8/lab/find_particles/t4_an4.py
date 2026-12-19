import importlib.util, math, sys, time, json
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("s4", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = 193
px = 1.745
dmin, dmax, rods, asp_sel = 20.0, 60.0, False, 1.7
a = np.load(LAB + "t4run_%d.npy" % seed).astype(float)
T = np.load(LAB + "t4truth_%d.npy" % seed)
n = a.shape[0]
W = T[T[:, 4] > 0]
objs, nall, mad, inf = mod._detect(a, px, dmin, dmax, rods, asp_sel)
sg = 0.2 * dmin / px
sb = float(np.clip(0.6 * dmax / px, 8.0, 40.0))
g, mad = mod._contrast(a, ndi.gaussian_filter(a, sb), sg)
w = ~ndi.binary_dilation(g / mad < -3.0, iterations=3)
bg = ndi.gaussian_filter(a * w, sb) / np.maximum(ndi.gaussian_filter(w.astype(float), sb), 1e-3)
g, mad = mod._contrast(a, bg, sg)
z = g / mad
cls = []
for (r, c, d, asp) in objs:
    dall = np.hypot(T[:, 0] - r, T[:, 1] - c) * px
    k = np.where(dall <= 0.5 * T[:, 2] + 5)[0]
    if len(k) == 0:
        cls.append(0)      # no true particle of any class
    elif T[k[0], 4] > 0:
        cls.append(2)      # wanted
    else:
        cls.append(1)      # other class

cls = np.array(cls)
O = np.array(objs)
ri, ci = np.round(O[:, 0]).astype(int), np.round(O[:, 1]).astype(int)
zmin = np.array([z[max(0, r - 2):r + 3, max(0, c - 2):c + 3].min() for r, c in zip(ri, ci)])
print("objs", len(O), "classes: none %d other %d wanted %d" % ((cls == 0).sum(), (cls == 1).sum(), (cls == 2).sum()))
for lo, hi in ((18, 24), (24, 30), (30, 40), (40, 50), (50, 70)):
    s = (O[:, 2] >= lo) & (O[:, 2] < hi)
    print("d %d-%d: n %d | none %d other %d wanted %d | zmin median: none %.1f other %.1f wanted %.1f" % (
        lo, hi, s.sum(), (s & (cls == 0)).sum(), (s & (cls == 1)).sum(), (s & (cls == 2)).sum(),
        np.median(zmin[s & (cls == 0)]) if (s & (cls == 0)).any() else 0, np.median(zmin[s & (cls == 1)]) if (s & (cls == 1)).any() else 0,
        np.median(zmin[s & (cls == 2)]) if (s & (cls == 2)).any() else 0))
for lo, hi in ((0, -8), (-8, -12), (-12, -20), (-20, -40), (-40, -1000)):
    s = (zmin <= lo) & (zmin > hi)
    print("zmin %d..%d: n %d none %d other %d wanted %d" % (lo, hi, s.sum(), (s & (cls == 0)).sum(), (s & (cls == 1)).sum(), (s & (cls == 2)).sum()))

from skimage.filters import threshold_otsu
Wb = W[(W[:, 0] > 5) & (W[:, 0] < n - 5) & (W[:, 1] > 5) & (W[:, 1] < n - 5)]
print('wanted in view', len(Wb))
for t in (-30, -40, -60, -80, -100, -130, -170):
    s_ = zmin <= t
    tp = (s_ & (cls == 2)).sum(); nn = s_.sum()
    pr = tp / max(nn, 1); rc = tp / len(Wb)
    print('zmin<=%d: n %d tp %d other %d none %d prec %.2f rec %.2f f1 %.2f' % (t, nn, tp, (s_ & (cls == 1)).sum(), (s_ & (cls == 0)).sum(), pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)))
ld = np.log10(-zmin + 1e-3)
to = threshold_otsu(ld)
print('otsu on log10 depth of returned objs: depth', 10 ** to)
print('hist log10 depth', np.histogram(ld, bins=np.arange(0, 3.01, 0.25)))
print('hist wanted    ', np.histogram(ld[cls == 2], bins=np.arange(0, 3.01, 0.25))[0])
print('hist none      ', np.histogram(ld[cls == 0], bins=np.arange(0, 3.01, 0.25))[0])
