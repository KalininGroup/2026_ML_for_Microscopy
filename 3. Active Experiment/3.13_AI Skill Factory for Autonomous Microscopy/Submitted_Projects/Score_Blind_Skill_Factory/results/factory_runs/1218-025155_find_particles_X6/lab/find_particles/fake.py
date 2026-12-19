"""Simulated nonlinear, asymmetric stage + synthetic specimen: tests the closed-loop tile placement of the skill."""
import importlib.util, math, sys, time
import numpy as np
from scipy import ndimage as ndi

SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

PX = 2.936
TH = math.radians(6.3)
R = np.array([[math.cos(TH), -math.sin(TH)], [math.sin(TH), math.cos(TH)]])
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
mode = sys.argv[2] if len(sys.argv) > 2 else "nonlin"
W = 6000
imp = np.zeros((W, W))
for _ in range(12000):
    r, c = rng.integers(0, W, 2)
    imp[r, c] += rng.uniform(0.3, 1.5)
spec_img = 1.0 - 0.12 * ndi.gaussian_filter(imp, 2.5) * 2 * math.pi * 6.25
spec_img *= 1.0 + 0.0


class Res:
    pass


class FakeM:
    def __init__(self):
        self.pos = np.zeros(2)           # true world position (nm) of view centre rel. to start
        self.cmd = np.zeros(2)

        class O: intensity = 0.55
        self.optics = O()
        outer = self

        class Acq:
            def acquire_camera_image(self, cam, n, t):
                return outer.image(n, t)
        self.acquisition = Acq()

    def stage_true(self, s):
        sx, sy = s
        if mode == "nonlin":
            gy = 0.73 if sy >= 0 else 0.45
            wx = 0.82 * sx + 0.05 * sy + 2e-5 * sx * abs(sx)
            wy = gy * sy + 3e-4 * sy * abs(sy) * (1 if sy > 0 else 0)
        else:
            wx, wy = 0.85 * sx, 0.8 * sy
        return np.array([wx, wy]) + rng.normal(0, 20, 2)

    def image(self, n, t):
        res = Res()
        c0 = W / 2
        # features displacement D (px) = -R w / px; the view centre in canvas px = c0 + R w / px
        ctr = c0 + (R @ self.pos) / PX
        if n == 256:
            a = np.full((256, 256), 8000.0)
        else:
            r0, c0_ = int(round(ctr[0] - n / 2)), int(round(ctr[1] - n / 2))
            crop = spec_img[r0:r0 + n, c0_:c0_ + n]
            crop = np.pad(crop, ((0, n - crop.shape[0]), (0, n - crop.shape[1])), mode="edge")
            a = 30000.0 * crop * (1 + rng.normal(0, 0.015 / math.sqrt(t / 0.5), crop.shape))
        res.data = a
        class B: pass
        res.metadata = B(); res.metadata.binary_result = B(); res.metadata.binary_result.pixel_size = B()
        res.metadata.binary_result.pixel_size.x = PX * 1e-9
        self.last_ctr = ctr
        return res


m = FakeM()
mod._grab = lambda mm, n=None, t=None: (m.image(n or 1024, t or 0.5).data, PX)
log = []


def move(dx, dy):
    m.pos = m.stage_true(np.array([dx, dy]))
    log.append((dx, dy, m.pos.copy()))


t0 = time.time()
tiles, C, px, M, n, info = mod._acquire(m, move, {})
print('time %.1f' % (time.time() - t0), 'n tiles', len(tiles), 'failed', info['n_images_failed'])
print('angle', info['axes_angle_deg'], 'reg ok', info['reg_ok'])
print('quality', [round(q, 2) for q in info['reg_quality']])
# truth centres of the tiles (canvas px offsets) from the move log: tile index mapping = successive moves w/o failures not tracked; check using positions
true_c = [(R @ lg[2]) / PX for lg in log]
print('first moves true px', [np.round(t, 0).tolist() for t in true_c[:12]])
print('registered C', [np.round(c, 0).tolist() for c in C])
