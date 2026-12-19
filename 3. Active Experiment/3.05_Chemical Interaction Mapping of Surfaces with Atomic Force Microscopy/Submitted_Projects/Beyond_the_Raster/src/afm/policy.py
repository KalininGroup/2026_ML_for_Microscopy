"""Batch experimental design: minimise spatial posterior variance in each plane."""
from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist

from .reconstruct import DECAY, LEVELS, equilibrium, kernel, reconstruct, transform

COUNTS = (11, 9, 11, 9, 8, 7, 6, 5, 4, 4, 4, 4, 5, 6, 7)
SIDE = 19
AXIS = np.linspace(0.5, 19.4, SIDE)
CANDIDATES = np.stack(np.meshgrid(AXIS, AXIS), axis=-1).reshape(-1, 2)


@lru_cache
def prior(level):
    return kernel(cdist(CANDIDATES, CANDIDATES), min(5., 2.2 + level*0.45))


class Policy:
    def __init__(self, method, probe, protocol):
        self.adaptive = method == "adaptive"
        self.probe = probe
        self.p = protocol
        self.cov = [prior(z).copy() for z in LEVELS]
        self.occupied = np.zeros((len(LEVELS), len(CANDIDATES)), bool)
        self.previous_pass = False
        self.counts = np.array(COUNTS)

    def choose(self, j):
        cov = self.cov[j]
        # Sherman-Morrison update; objective is the integrated variance drop.
        var = cov.diagonal() + 0.005
        gain = np.round(np.sum(cov*cov, axis=0) / var, 10)
        gain[self.occupied[j]] = -np.inf
        i = int(np.argmax(gain))
        cov -= np.outer(cov[:, i], cov[:, i])/var[i]
        self.occupied[j, i] = True
        return CANDIDATES[i]

    def packet(self, meter, index):
        for j, (z, count) in enumerate(zip(LEVELS, self.counts)):
            for k in range(count):
                x, y = self.choose(j)
                meter.measure(x, y, z, 0.035 if k else 0.135)
        est = reconstruct(meter.history, CANDIDATES, self.p["heights_A"], self.probe)
        near = np.isin(self.p["heights_A"], self.p["near_A"])
        if self.adaptive:
            # Allocate the next packet by the reduction in near-energy risk
            # from adding one site, using Var[error] ~ spatial power/n.
            log = meter.history
            df = equilibrium(log, self.probe)
            z = np.array([r.z for r in log])
            w = transform(self.probe, tuple(self.p["near_A"]))
            sensitivity = w[:, :6].copy()
            sensitivity[:, 4] += w @ DECAY
            risk = np.mean(sensitivity**2, axis=0) * [
                np.var(df[z == level], ddof=1) for level in LEVELS[:6]]
            # Retain at least half the static allocation for exploration.
            self.counts[:6] = (np.array(COUNTS[:6])+1)//2
            for _ in range(sum(COUNTS[:6])-sum(self.counts[:6])):
                n = self.occupied[:6].sum(axis=1) + self.counts[:6]
                self.counts[np.argmax(risk/(n*(n+1)))] += 1
        total = float(np.sqrt(np.mean(est["sd"]**2))*1000)
        lateral = float(np.sqrt(np.mean(est["contrast_var"][near]))*1000)
        targets = self.p["targets_meV"]
        predicted_signal = np.sqrt(np.mean(np.var(est["total"][near], axis=1)))*1000
        passed = (total <= targets["total"] and lateral <= targets["near_contrast"]
                  and lateral < predicted_signal)
        stop = self.previous_pass and passed
        self.previous_pass = passed
        return dict(packet=index+1, expected_total=total, expected_contrast=lateral,
                    stop=bool(stop))
