import math, sys, numpy as np, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles")
import fake_test as ft
from autoscript_tem_microscope_client.enumerations import CameraType

skill = ft.skill
world = ft.make_world(1)
Pt = np.array([[0, 1], [1, 0]], float)
fk = ft.Fake(world, Pt, 0.85, seed=1)
fk.optics.intensity = 0.6
fk.optics.magnification.value = ft.MAGS[10 - 0]  # some mag
mag = fk.optics.magnification.value
# use 17500
for v in ft.MAGS:
    if v.nominal == 17500:
        fk.optics.magnification.value = v
a, px = skill._grab(fk, 1024, 0.2)
print("px", px)
objs, mad, nall = skill._detect(a, px, 20.0, 60.0, False, 1.7)
print("n objs", len(objs), nall)
P = skill._polar(np.array([[0, 1], [1, 0]], float))   # S for the fake is  P_true with sign: feature shift = P_true*dcmd/px
n = a.shape[0]
centre = fk.act + fk.off
tx = np.array([[p["x"], p["y"]] for p in world])
for sgn in (1, -1):
    ok = 0
    for (cr, cc, d, asp, e) in objs:
        q = np.array([cr - (n - 1) / 2, cc - (n - 1) / 2])
        X = -px * (Pt.T @ q) * sgn
        w = centre + X
        dd = np.hypot(tx[:, 0] - w[0], tx[:, 1] - w[1])
        i = int(np.argmin(dd))
        if dd[i] < 0.5 * world[i]["d"] + 5:
            ok += 1
    print("sign", sgn, "matched", ok, "of", len(objs))
# Overall found vs particles: false detections stats
fp = []
for (cr, cc, d, asp, e) in objs:
    q = np.array([cr - (n - 1) / 2, cc - (n - 1) / 2])
    w = centre - px * (Pt.T @ q)
    dd = np.hypot(tx[:, 0] - w[0], tx[:, 1] - w[1])
    i = int(np.argmin(dd))
    if not dd[i] < 0.5 * world[i]["d"] + 5:
        fp.append((round(cr), round(cc), round(d, 1), round(asp, 2), round(dd[i], 1), round(world[i]["d"], 1), world[i]["kind"]))
print(len(fp), fp[:25])
