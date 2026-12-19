"""Average two committed causal predictions. Share the unchanged physical reconstruction."""

from .temporal import Detector as Network
from .confirmed import Detector as Trees


class Detector:
    def __init__(self, info):
        self.network = Network(info)
        self.trees = Trees(info)

    def step(self, y, a, b):
        p, c = self.network.step(y, a, b)
        q, d = self.trees.step(y, a, b)
        return 0.5 * (p + q), 0.5 * (c + d)

    def finalize(self):
        return self.network.finalize()
