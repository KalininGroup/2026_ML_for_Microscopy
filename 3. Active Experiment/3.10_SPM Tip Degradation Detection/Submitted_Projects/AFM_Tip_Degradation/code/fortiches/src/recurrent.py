from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit, logsumexp
from .late_detector import Detector as Parent
import json

ROOT = Path(__file__).resolve().parents[1] / "recurrent"


@lru_cache
def weights():
    with np.load(ROOT / "model.npz") as data:
        return dict(data)


@lru_cache
def calibration():
    return json.loads((ROOT / "calibration.json").read_text())


def advance(x, h, w):
    x = np.clip((x - w["mean"]) / w["scale"], -6, 6)
    u = np.tanh(w["embed.weight"] @ x + w["embed.bias"])
    a, b, c = np.split(w["gru.weight_ih_l0"] @ u + w["gru.bias_ih_l0"], 3)
    d, e, f = np.split(w["gru.weight_hh_l0"] @ h + w["gru.bias_hh_l0"], 3)
    z = expit(b + e)
    h = z * h + (1 - z) * np.tanh(c + expit(a + d) * f)
    return h, w["out.weight"] @ h + w["out.bias"]


class Trace(Parent):
    def __init__(self, info):
        super().__init__(info)
        self.hidden = np.zeros(64, dtype="f")
        self.memory_history = []
        self.memory_peak = -np.inf

    def step(self, y, a, b):
        p, c = super().step(y, a, b)
        if y >= 103 and (y + 1) % 8 == 0:
            s = self.network.net
            x = np.arcsinh((np.stack(s.x[-8:]) - s.center) / s.scale).astype("f")
            self.hidden, v = advance(np.r_[x.mean(0), x.std(0)], self.hidden, weights())
            self.memory_history.append(float(v[1] - logsumexp(v[[0, 2, 3, 4]])))
            if len(self.memory_history) >= 3:
                self.memory_peak = max(self.memory_peak, min(self.memory_history[-3:]))
        self.parent_result = p, c
        return p, c


class Detector(Trace):
    def step(self, y, a, b):
        p, c = super().step(y, a, b)
        if self.memory_peak <= calibration()["cut"] or p >= 0.9:
            return p, c
        out = np.array([0.1, 0.9, 0, 0, 0])
        if p > 0:
            out[1:] = c[1:] * (0.9 / p)
        return 0.9, out
