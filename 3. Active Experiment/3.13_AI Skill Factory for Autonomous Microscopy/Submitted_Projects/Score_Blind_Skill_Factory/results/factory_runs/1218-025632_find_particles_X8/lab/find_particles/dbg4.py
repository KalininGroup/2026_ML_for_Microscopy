import math, sys, numpy as np, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles")
import fake_test as ft

skill = ft.skill
world = ft.make_world(3)
Pt = np.array([[0, 1], [1, 0]], float)
fk = ft.Fake(world, Pt, 0.8, seed=3)
fk.optics.intensity = 0.557
for v in ft.MAGS:
    if v.nominal == 36000:
        fk.optics.magnification.value = v
a, px = skill._grab(fk, 1024, 0.2)
print("px", px, "mean", a.mean())
objs, mad, nall = skill._detect(a, px, 10.0, 30.0, False, 1.7)
n = a.shape[0]
centre = fk.act + fk.off
tx = np.array([[p["x"], p["y"]] for p in world])
ok = 0
for (cr, cc, d, asp, e) in objs:
    q = np.array([cr - (n - 1) / 2, cc - (n - 1) / 2])
    w = centre - px * (Pt.T @ q)
    dd = np.hypot(tx[:, 0] - w[0], tx[:, 1] - w[1])
    i = int(np.argmin(dd))
    if dd[i] < 0.5 * world[i]["d"] + 5:
        ok += 1
print("tile0 objs", len(objs), "matched", ok, "all-class objs", nall)
# true wanted particles inside the central part of the tile
sel = []
for p in world:
    if 10 <= p["d"] <= 30 and p["asp"] <= 1.6:
        r_rel = np.array([p["x"], p["y"]]) - centre
        q = -(Pt @ r_rel) / px
        cr, cc = q + (n - 1) / 2
        if 5 < cr < n - 5 and 5 < cc < n - 5:
            sel.append(p)
print("true wanted in tile", len(sel))
