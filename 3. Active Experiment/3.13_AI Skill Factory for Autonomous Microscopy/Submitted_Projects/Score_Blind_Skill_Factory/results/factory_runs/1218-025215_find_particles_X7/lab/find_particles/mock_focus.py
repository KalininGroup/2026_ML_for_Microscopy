"""Offline check (no twin): _small_particle_focus with a mock microscope whose images get stronger with underfocus."""
import importlib.util, types
import numpy as np

spec = importlib.util.spec_from_file_location("skm", "results/factory_runs/1218-025215_find_particles_X7/loop4/find_particles/try1/skill.py")
skm = importlib.util.module_from_spec(spec); spec.loader.exec_module(skm)

rng = np.random.default_rng(1)
pos = rng.uniform(20, 490, (60, 2))
state = {"df": 0.0}


def fake_acq(m, n, t):
    amp = 0.004 + 0.012 * min(-state["df"] / 6e-6, 1.0) if state["df"] < 0 else 0.004
    img = 1e5 * (1 + rng.normal(0, 0.0025, (n, n)))
    yy, xx = np.mgrid[0:n, 0:n]
    for x, y in pos:
        img *= 1 - amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0 ** 2))
    return img, 5.9


class F:
    @property
    def defocus(self):
        return state["df"]

    @defocus.setter
    def defocus(self, v):
        state["df"] = v


m = types.SimpleNamespace(optics=types.SimpleNamespace(focusing=types.SimpleNamespace(tem=F())))
skm._acq = fake_acq
info = {}
n = skm._small_particle_focus(m, 10.0, info)
print(n, info, "defocus now", state["df"])
