import math, sys, numpy as np, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles")
import fake_test as ft
from scipy import ndimage as ndi

skill = ft.skill
world = ft.make_world(1)
Pt = np.array([[0, 1], [1, 0]], float)
fk = ft.Fake(world, Pt, 0.85, seed=1)
fk.optics.intensity = 0.6
for v in ft.MAGS:
    if v.nominal == 17500:
        fk.optics.magnification.value = v
a, px = skill._grab(fk, 1024, 0.2)
print("mean", a.mean(), "std of flat part approx", a[:60, :60].std(), np.sqrt(a[:60, :60].mean()))
bg = ndi.gaussian_filter(a, max(10.0, 300.0 / px))
r = a / bg - 1
g = ndi.gaussian_filter(r, 1.0)
mad = 1.4826 * np.median(np.abs(g - np.median(g)))
print("mad", mad, "g std", g.std())
print("g at (313,629)", g[300:326:4, 615:645:4].round(4))
print("frac |g|>3mad", (np.abs(g) > 3 * mad).mean(), "frac>5", (np.abs(g) > 5 * mad).mean())
# pure noise image
b = fk.rng.poisson(np.full((1024, 1024), 19400.0)).astype(float)
objs, mad2, nall = skill._detect(b, px, 20.0, 60.0, False, 1.7)
print("pure noise objects", len(objs), nall, mad2)
