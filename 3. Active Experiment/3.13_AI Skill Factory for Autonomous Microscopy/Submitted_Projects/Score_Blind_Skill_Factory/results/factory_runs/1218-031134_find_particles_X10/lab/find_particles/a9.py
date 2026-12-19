import sys, math, time, importlib.util
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import a4

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
seed = int(sys.argv[1])
d, big, pix, cals = a4.load(seed)
mod = a4.mod


class Mag:
    def __init__(self, nominal):
        self.nominal, self.calibrated = nominal, nominal * 0.98


class Obj:
    pass


class Stage:
    def __init__(self):
        self.position = Obj(); self.position.x, self.position.y = d["truth"]["centre_nm"][0] * 1e-9, d["truth"]["centre_nm"][1] * 1e-9
        self.moves = []

    def absolute_move(self, p):
        self.moves.append((p.x, p.y))
        self._cur = p


class Mc:
    pass


m = Mc()
m.specimen = Obj(); m.specimen.stage = Stage()
m.optics = Obj(); m.optics.magnification = Obj()
m.optics.magnification.available_values = [Mag(20000), Mag(7300), Mag(11000)]
m.optics.magnification.value = m.optics.magnification.available_values[0]
m.optics.intensity = 0.457
state = {"calls": 0, "cal": 0, "big": 0}


class Img:
    def __init__(self, a, p):
        self.data = a
        self.metadata = Obj(); self.metadata.binary_result = Obj(); self.metadata.binary_result.pixel_size = Obj()
        self.metadata.binary_result.pixel_size.x = p * 1e-9


class Acq:
    def acquire_camera_image(self, cam, n, t):
        mag = m.optics.magnification.value.nominal
        di = m.optics.intensity - 0.457
        if n == 256:
            p = 8109.0 / 256
            yy, xx = np.mgrid[:256, :256]
            r = np.hypot(yy - 128, xx - 128) * p
            R = 3300 * abs(di) / 0.15
            a = np.where(r < R, 5000.0 * 0.05 / 0.05, 10.0) * (1 + 0.01 * np.random.randn(256, 256))
            return Img(a.astype(np.float32), p)
        if n == 1024:
            if mag == 20000:
                return Img(cals[0], 2.93603396)
            state["cal"] += 1
            return Img(cals[state["cal"]], 7.91920819)
        if n == 4096:
            state["big"] += 1
            if state["big"] == 1:
                return Img(big, pix)
            return Img(np.roll(big, -600, axis=1), pix)


m.acquisition = Acq()
t0 = time.time()
out = mod.run(m, **d["params"])
print("seconds", time.time() - t0)
print({k: v for k, v in out.items() if k != "positions_nm"})
print("n positions", len(out["positions_nm"]))
print("stage moves", m.specimen.stage.moves)
