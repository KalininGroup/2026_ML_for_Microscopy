"""Offline end-to-end test of run(): a fake microscope with a synthetic powder, rotated / mirrored image axes,
stage-calibration error and a converged-disc illumination at the start intensity."""
import importlib.util, math, sys, warnings, time
import numpy as np
from scipy import ndimage as ndi
warnings.filterwarnings("ignore")
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try3/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)

mirror = int(sys.argv[1]) if len(sys.argv) > 1 else 0
theta = math.radians(float(sys.argv[2]) if len(sys.argv) > 2 else 35.0)
lo = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
rng = np.random.default_rng(5)
PXS = 2.0  # scene px (nm)
R = 4500.0
S = int(2 * R / PXS)
scene = np.ones((S, S))
parts = []
for i in range(1800):
    d = float(np.exp(rng.uniform(np.log(8), np.log(100))))
    x, y = rng.uniform(-R + 100, R - 100, 2)
    parts.append((x, y, d))
    cx, cy = (x + R) / PXS, (y + R) / PXS
    rad = d / 2 / PXS
    y0, y1 = int(cy - rad - 3), int(cy + rad + 4); x0, x1 = int(cx - rad - 3), int(cx + rad + 4)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.hypot(xx - cx, yy - cy)
    scene[y0:y1, x0:x1] *= 1 - 0.01 * np.clip(0.5 - (r - rad), 0, 1)
scene = ndi.gaussian_filter(scene, 0.6)

Gtrue = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
if mirror:
    Gtrue = Gtrue @ np.diag([1, -1])
Ginv_true = np.linalg.inv(Gtrue)

class P:  # position
    def __init__(s, x=0.0, y=0.0): s.x, s.y = x, y

class Stage:
    def __init__(s):
        s.true = np.array([-953.0, -806.0]); s.err = np.array([0.0, 0.0])
    @property
    def position(s):
        return P(*(s.true + s.err) * 1e-9)   # readout (what is displayed)
    def absolute_move(s, sp):
        tgt = np.array([sp.x, sp.y]) * 1e9
        cur = s.true + s.err
        step = tgt - cur
        s.true = s.true + step * (0.85 + rng.normal(0, 0.15)) + rng.normal(0, 6, 2)     # 2 % scale error and 8 nm jitter, readout stays commanded
        s.err = s.err - step * 0.0
        s.readout = tgt

class StageR(Stage):
    @property
    def position(s):
        return P(*(getattr(s, "readout", s.true) * 1e-9))

class Tem:
    defocus = 0.0
class Foc:
    tem = Tem()
class Optics:
    intensity = 0.457138
    focusing = Foc()

class Acq:
    def __init__(s, st, op): s.st, s.op = st, op
    def acquire_camera_image(s, cam, n, t):
        field = 3006.5
        pxn = field / n
        I = s.op.intensity
        conv = abs(I - 0.457) < 0.06
        c0 = (n - 1) / 2
        rr, cc = np.mgrid[0:n, 0:n]
        q = np.stack([(cc - c0) * pxn, (rr - c0) * pxn])           # (x, y) image offsets, nm
        X = np.tensordot(Ginv_true, q, axes=1) + s.st.true[:, None, None]
        u = (X[0] + R) / PXS; v = (X[1] + R) / PXS
        a = ndi.map_coordinates(scene, [v, u], order=1, mode="nearest")
        kdf = (300.0 - s.op.focusing.tem.defocus * 1e9) / 2000.0
        a = 1.0 - kdf * 4.0 * (1.0 - a)
        mean = 20000.0 * t / 0.5 * (n / 1024.0) ** 0 * 4 / 4
        a = rng.poisson(a * mean * (pxn / 2.94) ** 2).astype(float)
        a += rng.normal(0, 0.006 * mean * (pxn / 2.94) ** 2, a.shape)
        if conv:
            rad2 = ((cc - c0 - 15) / (0.18 * n)) ** 2 + ((rr - c0 + 10) / (0.2 * n)) ** 2
            a = np.where(rad2 < 1, a * 30, 0.0)
        class Img: pass
        im = Img(); im.data = a
        class MD: pass
        im.metadata = MD(); im.metadata.binary_result = MD(); im.metadata.binary_result.pixel_size = MD()
        im.metadata.binary_result.pixel_size.x = pxn * 1e-9
        return im

class Mic:
    def __init__(s):
        s.specimen = type("S", (), {})(); s.specimen.stage = StageR()
        s.optics = Optics()
        s.acquisition = Acq(s.specimen.stage, s.optics)

m = Mic()
x0, y0 = m.specimen.stage.true
m.specimen.stage.readout = m.specimen.stage.true.copy()
t0 = time.time()
out = sk.run(m, size_nm=[lo, 3 * lo], aspect=[1.0, 1.6])
dt = time.time() - t0
print("defocus restored", m.optics.focusing.tem.defocus)
print("time %.1f s" % dt, {k: v for k, v in out.items() if k not in ("positions_nm", "all_detections", "log")})
print(out["log"])
# grading as in the bench, on the particles inside +-3000 around the start
sel = [(x, y, d) for (x, y, d) in parts if abs(x - x0) <= 3000 and abs(y - y0) <= 3000 and lo <= d <= 3 * lo]
found = out["positions_nm"]
used = set(); tp = 0
for fx, fy in found:
    for i, (x, y, d) in enumerate(sel):
        if i not in used and math.hypot(x - fx, y - fy) <= 0.5 * d + 5:
            used.add(i); tp += 1; break
prec = tp / len(found) if found else 0; rec = tp / len(sel) if sel else 1
f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
print("true", len(sel), "found", len(found), "matched", tp, "f1 %.3f" % f1, "intensity restored", m.optics.intensity)
print("stage back at", m.specimen.stage.position.x * 1e9, m.specimen.stage.position.y * 1e9, "start", x0, y0)

sys.exit(0)
det = np.array(out["all_detections"])
tx = np.array([q[0] for q in parts]); ty = np.array([q[1] for q in parts]); td = np.array([q[2] for q in parts])
errs = []
for x, y, d, a in det:
    dist = np.hypot(tx - x, ty - y); i = int(np.argmin(dist))
    errs.append((dist[i], d, td[i], a, x - tx[i], y - ty[i]))
errs = np.array(errs)
print("detections", len(det), "median pos err %.1f nm" % np.median(errs[:, 0]), "frac within 10 nm %.2f" % np.mean(errs[:, 0] < 10))
good = errs[errs[:, 0] < 12]
print("mean dx, dy of good", good[:, 4].mean(), good[:, 5].mean())
for lo_, hi_ in [(8, 14), (14, 20), (20, 30), (30, 45), (45, 70), (70, 100)]:
    sel_ = good[(good[:, 2] >= lo_) & (good[:, 2] < hi_)]
    if len(sel_):
        print("true d %d-%d: n %d  est mean %.1f sd %.1f asp mean %.2f  pos err mean %.1f" % (lo_, hi_, len(sel_), sel_[:, 1].mean(), sel_[:, 1].std(), sel_[:, 3].mean(), sel_[:, 0].mean()))

print("per-region mean error of detections matched within 70 nm (region = nearest tile pose):")
poses = np.array(out["tile_poses_nm"])
reg = []
for x, y, d, a in det:
    dist = np.hypot(tx - x, ty - y); i = int(np.argmin(dist))
    if dist[i] < 70:
        k = int(np.argmin(np.hypot(poses[:, 0] - x, poses[:, 1] - y)))
        reg.append((k, x - tx[i], y - ty[i]))
reg = np.array(reg)
for k in range(len(poses)):
    r_ = reg[reg[:, 0] == k]
    if len(r_):
        print("tile", k, "pose", np.round(poses[k]), "n", len(r_), "mean err", np.round(r_[:, 1:].mean(0), 1), "sd", np.round(r_[:, 1:].std(0), 1))
