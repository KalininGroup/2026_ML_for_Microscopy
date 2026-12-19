import math
import numpy as np

# synthetic check of the least-squares axes refit: true map with a 5.3 deg rotation + mirror, stage moves with random errors
rng = np.random.default_rng(0)
th = math.radians(5.3)
Rt = np.array([[math.sin(th), math.cos(th)], [math.cos(th), -math.sin(th)]]) * 0.28       # stage nm -> image px
cmd = np.array([[1503, 0], [0, 1503], [-1500, 0], [0, -1500], [1500, 1500], [-1500, 1500], [1500, -1500], [-1500, -1500.]])
errs = []
for trial in range(200):
    img = (cmd + rng.normal(0, 30, cmd.shape)) @ Rt.T            # stage errors of 30 nm rms per axis
    two = np.array([img[0] / 1503, img[1] / 1503]).T            # first two moves only
    for name, A in (("two", two), ("all", np.linalg.lstsq(cmd, img, rcond=None)[0].T)):
        u, s, vt = np.linalg.svd(np.linalg.inv(A)); rot = u @ vt
        ref = np.linalg.svd(np.linalg.inv(Rt)); rref = ref[0] @ ref[2]
        d = np.linalg.inv(rref) @ rot
        errs.append((name, math.degrees(math.atan2(d[1, 0], d[0, 0]))))
for name in ("two", "all"):
    e = np.array([x[1] for x in errs if x[0] == name])
    print(name, "rms angle error deg", round(float(np.sqrt((e ** 2).mean())), 3))
