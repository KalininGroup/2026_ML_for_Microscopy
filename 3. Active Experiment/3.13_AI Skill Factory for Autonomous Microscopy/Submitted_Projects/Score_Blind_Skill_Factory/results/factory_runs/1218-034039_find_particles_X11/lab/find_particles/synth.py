import importlib.util, math, warnings
import numpy as np
from scipy import ndimage as ndi
warnings.filterwarnings("ignore")
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try1/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)

rng = np.random.default_rng(3)
px = 2.936
S = 2000
yy, xx = np.mgrid[0:S, 0:S]
scene = np.ones((S, S))
parts = []
for i in range(1500):
    d = rng.choice([10, 14, 20, 30, 45, 70]) / px      # diameter px
    cx, cy = rng.uniform(20, S - 20, 2)
    parts.append((cx, cy, d))
    r = np.hypot(xx - cx, yy - cy)
    sl = (slice(max(0, int(cy - d)), int(cy + d) + 2), slice(max(0, int(cx - d)), int(cx + d) + 2))
    scene[sl] *= 1 - 0.08 * np.clip(0.5 - (r[sl] - d / 2) / 1.5, 0, 1)
scene = ndi.gaussian_filter(scene, 1.0)
def tile(x0, y0, n=1024, mean=20000):
    a = scene[y0:y0 + n, x0:x0 + n] * mean
    a = a * (1 + 0.1 * np.linspace(-1, 1, n)[None, :])
    return rng.poisson(a).astype(float) + rng.normal(0, 0.008 * mean, a.shape)
A = tile(100, 100); B = tile(100 + 700, 100 + 650)
# B content moved by (-700, -650) in (x, y): d(rows, cols) = (-650, -700)
d, q = sk._register(sk._prep(A), sk._prep(B), np.array([-640.0, -690.0]))
print("register: got", d, "q", q, "expected [-650 -700]")
d2, q2 = sk._xcorr_shift(sk._prep(A[:512, :512]), sk._prep(A[:512, :512][::1, ::1]), 100)
print("self shift", d2, q2)
C = tile(100 + 90, 100 + 40, n=512); A5 = tile(100, 100, n=512)
d3, q3 = sk._xcorr_shift(sk._prep(A5), sk._prep(C), 200)
print("cal-type shift", d3, q3, "expected (-40, -90) approx (different noise)")

# detection vs truth
dets, sg = sk._detect(A, px, 10.0)
print("n dets", len(dets), "sg", sg)
tr = [(cx - 0, cy - 0, d_) for (cx, cy, d_) in parts if 100 + 10 < cx < 100 + 1014 and 100 + 10 < cy < 100 + 1014]
tr = [(cx - 100, cy - 100, d_) for (cx, cy, d_) in tr]
tx = np.array([t[0] for t in tr]); ty = np.array([t[1] for t in tr])
hit = 0; errs = []
for o in dets:
    dd = np.hypot(tx - o["col"], ty - o["row"]); i = int(np.argmin(dd))
    if dd[i] < 3:
        hit += 1
        d_eq, asp = sk._measure(o, px, 1.3)
        errs.append((tr[i][2] * px, d_eq, asp))
errs = np.array(errs)
print("truth in tile", len(tr), "detected", len(dets), "matched", hit)
for dtrue in sorted(set(np.round(errs[:, 0], 0))):
    sel = errs[np.round(errs[:, 0], 0) == dtrue]
    ntrue = sum(1 for t in tr if round(t[2] * px) == dtrue)
    print("  d_true %5.1f  found %3d of %3d  d_est mean %.1f sd %.1f  asp mean %.2f" % (dtrue, len(sel), ntrue, sel[:, 1].mean(), sel[:, 1].std(), sel[:, 2].mean()))
