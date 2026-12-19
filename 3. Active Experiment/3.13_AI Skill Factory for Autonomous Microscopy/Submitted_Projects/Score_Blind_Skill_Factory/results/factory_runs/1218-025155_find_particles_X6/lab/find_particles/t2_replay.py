"""Replay the recorded tiles of a run through the skill's run() with a stub microscope (development only)."""
import importlib.util
import pickle
import sys
import types
import warnings

import numpy as np

warnings.filterwarnings('ignore')
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk', sys.argv[1])
sk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk)
r = pickle.load(open(LAB + sys.argv[2] + '.pkl', 'rb'))
queue = [(i['img'].astype(float), i['px']) for i in r['imgs']]


def fake_grab(m, n, t):
    if n == 256:
        return np.full((256, 256), 1000.0), 2.9
    return queue.pop(0)


class St:
    position = types.SimpleNamespace(x=0.0, y=0.0)

    def absolute_move(self, p):
        pass


m = types.SimpleNamespace(specimen=types.SimpleNamespace(stage=St()), optics=types.SimpleNamespace(intensity=0.457))
sk._grab = fake_grab
out = sk.run(m, **r['params'])
print({k: v for k, v in out.items() if k not in ('positions_nm', 'intensity_scan')})
