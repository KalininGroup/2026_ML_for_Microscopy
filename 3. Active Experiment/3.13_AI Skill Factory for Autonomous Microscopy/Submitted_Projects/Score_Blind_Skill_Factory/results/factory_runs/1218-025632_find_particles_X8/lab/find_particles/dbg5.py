import math, sys, numpy as np, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles")
import fake_test as ft
from autoscript_tem_microscope_client.structures import StagePosition

skill = ft.skill
world = ft.make_world(3)
Pt = np.array([[0, 1], [1, 0]], float)
fk = ft.Fake(world, Pt, 0.8, seed=3)
fk.optics.intensity = 0.557
for v in ft.MAGS:
    if v.nominal == 36000:
        fk.optics.magnification.value = v
img0, px = skill._grab(fk, 1024, 0.2)
p0 = fk.start.copy()
pr0 = skill._prep(img0)
act0 = fk.act.copy()
field = 1024 * px
for frac_cmd in (0.2, 0.4, 0.63, 0.8):
    for ax in (0, 1):
        cmd = p0.copy()
        cmd[ax] += frac_cmd * field / 0.8
        fk.absolute_move(StagePosition(x=cmd[0] * 1e-9, y=cmd[1] * 1e-9))
        img, _ = skill._grab(fk, 1024, 0.2)
        pr = skill._prep(img)
        dtrue = Pt @ (fk.act - act0) / px
        d_blind, qb = skill._register(pr0, pr, (0.0, 0.0))
        d_pred, qp = skill._register(pr0, pr, dtrue + np.array([3.0, -4.0]))
        print("frac %.2f ax %d true %s blind %s q=%.2f | pred-seeded %s q=%.2f" % (
            frac_cmd, ax, np.round(dtrue, 1), None if d_blind is None else np.round(d_blind, 1), qb,
            None if d_pred is None else np.round(d_pred, 1), qp))
        fk.absolute_move(StagePosition(x=p0[0] * 1e-9, y=p0[1] * 1e-9))
        act0 = act0  # the actual position keeps drifting by random 8 nm: recompute reference
        # re-take reference at this location
        img0, _ = skill._grab(fk, 1024, 0.2)
        pr0 = skill._prep(img0)
        act0 = fk.act.copy()
