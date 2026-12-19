"""Offline check of the control flow of try1/skill.py with a synthetic microscope (no twin)."""
import sys, importlib.util, types
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "<repo>")
from factory import guard

PATH = "<repo>/results/factory_runs/1217-231416_autofocus/round1/tem_autofocus/try1/skill.py"
print("guard:", guard.check(open(PATH).read()))
spec = importlib.util.spec_from_file_location("skmod", PATH)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)


class Mock:
    def __init__(self, zf, texture=True, seed=0, pxpm_per_tilt=13e6 / 0.008, curv=0.0):
        rng = np.random.default_rng(seed)
        big = rng.normal(size=(1024, 1024))
        self.tex = ndi.gaussian_filter(big, 2.0) * 3000 if texture else np.zeros((1024, 1024))
        self.zf, self.z, self.tilt = zf, 0.0, 0.0
        self.k = pxpm_per_tilt
        self.curv = curv
        self.rng = rng
        self.n = 0
        self.stage = types.SimpleNamespace(position=types.SimpleNamespace(x=0.0, y=0.0), absolute_move=self._move)
        self.optics = types.SimpleNamespace(
            focusing=types.SimpleNamespace(tem=self),
            deflectors=self)
        self.acquisition = self
        self.specimen = types.SimpleNamespace(stage=self.stage)

    def _move(self, p):
        self.stage.position = types.SimpleNamespace(x=p.x, y=p.y)
        self.tex = np.roll(self.tex, 300, axis=0)

    @property
    def defocus(self): return self.z
    @defocus.setter
    def defocus(self, v): self.z = v
    @property
    def beam_tilt(self): return (self.tilt, 0.0)
    @beam_tilt.setter
    def beam_tilt(self, v): self.tilt = v[0]

    def acquire_camera_image(self, cam, size, t):
        self.n += 1
        dz = self.z - self.zf
        shift_row = self.tilt * self.k * dz * (1 + self.curv * dz * 1e6)
        shift_col = 0.1 * shift_row
        sh = ndi.shift(self.tex, (shift_row, shift_col), order=1, mode="wrap")
        c = (size - 0) // 2
        crop = sh[512 - c:512 + c, 512 - c:512 + c]
        amp = 1.0
        im = 10000 + crop * amp * (0.2 + abs(dz) * 1e6 * 0.5) + self.rng.normal(size=crop.shape) * 100
        return types.SimpleNamespace(data=im)


worst = 0
for seed, (zf, z0) in enumerate([(0.0, 2.9e-6), (0.0, -2.9e-6), (0.0, 0.5e-6), (0.0, -0.6e-6), (0.0, 3.0e-6), (0.0, 1.5e-6)]):
    for curv in (0.0, 0.03):
        m = Mock(zf, seed=seed, curv=curv)
        m.z = z0
        r = mod.run(m)
        err = (r["defocus_m"] - zf) * 1e9
        worst = max(worst, abs(err))
        print("start %+.1f um curv %.2f -> err %.1f nm n=%d method=%s tilt_end=%s" % (z0 * 1e6, curv, err, m.n, r["method"], m.tilt), r.get("error"))
m = Mock(0.0, texture=False); m.z = 2e-6
r = mod.run(m)
print("featureless:", r, m.n)
print("worst", worst)
