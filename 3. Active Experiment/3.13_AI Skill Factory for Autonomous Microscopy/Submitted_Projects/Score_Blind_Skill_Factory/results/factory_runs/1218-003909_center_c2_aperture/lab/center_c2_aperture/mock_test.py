"""Offline logic test (no twin): synthetic microscope following the model measured in exp2/exp3
(disc radius ~ 4400|I-Ic| px at 512, centre walk F(I)(a-a*), direction-dependent hysteresis shift)."""
import importlib.util
import numpy as np
from types import SimpleNamespace as NS

SK = "results/factory_runs/1218-003909_center_c2_aperture/round1/center_c2_aperture/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

IC = 0.4787


class Mock:
    def __init__(self, astar, a0, i0=0.457138, h=(1.38, 0.85), seed=0):
        self.astar = np.array(astar, float)
        self._a = np.array(a0, float)
        self._i = i0
        self.dir = 1
        self.h = np.array(h)
        self.rng = np.random.default_rng(seed)
        mk = self
        class Intensity:
            pass
        self.optics = NS(aperture_mechanisms=NS(C2=self.C2(self)))
        self.acquisition = NS(acquire_camera_image=self.acquire)

    class C2:
        def __init__(self, mk):
            self.mk = mk

        @property
        def position(self):
            return NS(x=self.mk._a[0] * 1e-6, y=self.mk._a[1] * 1e-6)

        @position.setter
        def position(self, p):
            self.mk._a = np.array([p.x, p.y]) * 1e6

    def acquire(self, cam, size, expo):
        I = self._i
        r = 4400 * abs(I - IC) * size / 512
        F = 59.5 * (I - IC) * np.array([1, -1])
        c = np.array([256., 256.]) * size / 512 + (F * (self._a - self.astar)) * size / 512 + 0 * I
        c = c + self.dir * self.h * size / 512
        y, x = np.mgrid[0:size, 0:size]
        rr = np.hypot(x - c[0], y - c[1])
        d = np.clip((r - rr) / 1.5 + 0.5, 0, 1) * (3e5 if r > 5 else 0) * (4400 * 0.021 / max(r * 512 / size, 1)) ** 2
        d = d + self.rng.normal(0, 30, d.shape)
        d = np.clip(d, 0, None)
        if r > size * 0.6:                       # flood
            d = np.full((size, size), 15000.) + self.rng.normal(0, 600, d.shape)
        return NS(data=d)


def _set_i(self, v):
    self.dir = 1 if v > self._i else -1
    self._i = v


Mock.intensity = property(lambda self: self._i, lambda self, v: None)
# optics.intensity must be settable on self.optics: make optics an object proxying to mock
class Optics:
    def __init__(self, mk):
        self.mk = mk
        self.aperture_mechanisms = NS(C2=mk.C2(mk))

    @property
    def intensity(self):
        return self.mk._i

    @intensity.setter
    def intensity(self, v):
        self.mk.dir = 1 if v > self.mk._i else -1
        self.mk._i = float(v)


for k, (astar, a0, i0) in enumerate([((5, -3), (12.3, -5.7), 0.457138), ((-8, 4), (-2, 10), 0.457138),
                                     ((0, 0), (6, -9), 0.50), ((3, 3), (4, 5), 0.40)]):
    mk = Mock(astar, a0, i0, seed=k)
    mk.optics = Optics(mk)
    res = mod.run(mk)
    a = mk._a
    err = np.linalg.norm(a - mk.astar)
    print(k, "final err um %.3f" % err, "ok", res.get("ok"), "frames", res.get("n_frames"), "I", res.get("intensity_lo"),
          res.get("intensity_hi"), res.get("reason"), "int restored", mk._i)
