"""Causal second opinion for blunting and double tips. No change to reconstruction."""

from .src.refinement.fracture import Detector as Base
from .infer import bands, advance, weights
import numpy as np

SEEDS = (31, 40, 41)
CUT = (2.16, 1.93)


def margin(logits):
    rel = logits[:, 1:] - logits[:, :1]
    m = rel.mean(0)
    return np.array(
        [
            m[k] - 0.5 * rel[:, k].std() - 0.5 * max(0.0, np.delete(m, k).max())
            for k in (0, 2)
        ]
    )


class Detector(Base):
    def __init__(self, info):
        super().__init__(info)
        self.band_rows = []
        self.first_features = []
        self.states = [np.zeros(64, dtype="f") for _ in SEEDS]
        self.prev_margin = np.full(2, -np.inf)
        self.extra_class = 0
        self.extra_pitch = float(info["pixel_size_nm"])

    def step(self, y, a, b):
        p, c = super().step(y, a, b)
        if self.trigger is not None:
            return p, c
        if not self.extra_class:
            self.band_rows.append((a.copy(), b.copy()))
            if len(self.band_rows) == 16:
                u, v = np.stack(self.band_rows, axis=1)
                self.band_rows.clear()
                x = bands(u, v, self.extra_pitch)[0]
                if len(self.first_features) < 6:
                    self.first_features.append(x)
                    if len(self.first_features) == 6:
                        self.center = np.mean(self.first_features, 0)
                        self.spread = np.std(self.first_features, 0) + 0.002
                else:
                    z = np.r_[np.arcsinh((x - self.center) / self.spread), x]
                    logits = []
                    for i, seed in enumerate(SEEDS):
                        self.states[i], logit = advance(
                            z, self.states[i], weights(seed)
                        )
                        logits.append(logit)
                    current = margin(np.stack(logits))
                    d = np.minimum(current, self.prev_margin)
                    self.prev_margin = current
                    if np.any(d > CUT):
                        self.extra_class = (1, 3)[
                            int(np.argmax(np.where(d > CUT, d, -np.inf)))
                        ]
        if self.extra_class:
            c = np.zeros(5)
            c[0], c[self.extra_class] = 0.1, 0.9
            return 0.9, c
        return p, c
