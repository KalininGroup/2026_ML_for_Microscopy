import math, sys, numpy as np, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles")
import fake_test as ft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
skill = ft.skill
world = ft.make_world(1)
Pt = np.array([[0, 1], [1, 0]], float)
fk = ft.Fake(world, Pt, 0.85, seed=1)
fk.optics.intensity = 0.6
for v in ft.MAGS:
    if v.nominal == 17500:
        fk.optics.magnification.value = v
a, px = skill._grab(fk, 1024, 0.2)
objs, mad, nall = skill._detect(a, px, 20.0, 60.0, False, 1.7)
n = a.shape[0]
centre = fk.act + fk.off
fig, ax = plt.subplots(1, 1, figsize=(10, 10))
ax.imshow(a, cmap="gray", vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.5))
for p in world:
    r_rel = np.array([p["x"], p["y"]]) - centre
    q = -(Pt @ r_rel) / px
    cr, cc = q + (n - 1) / 2
    if 0 <= cr < n and 0 <= cc < n:
        ax.add_patch(plt.Circle((cc, cr), p["d"] / px / 2 + 2, fill=False, color="lime", lw=0.6))
for (cr, cc, d, asp, e) in objs:
    ax.plot(cc, cr, "r+", ms=8)
ax.set_xlim(250, 750)
ax.set_ylim(750, 250)
fig.savefig(LAB + "dbg2.png", dpi=80)
