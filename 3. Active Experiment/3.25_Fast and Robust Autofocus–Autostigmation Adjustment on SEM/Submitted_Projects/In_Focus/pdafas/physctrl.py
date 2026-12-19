"""Training-free physics controllers built on mid-frequency spectral power.

Finding (see pdafas.physics): the expert-labelled optimum is the setting with the highest
mean log power in a mid-frequency band in 36 of 40 SEM-FASTGym volumes for bands [2,5)
and 38 of 40 for bands [3,6). The lowest and the highest radial bands respond least to blur
and the mid bands most. A high/low ratio (bands [4,8) minus [0,2), the naive baseline's
measure) peaks at the label in only 18 of 40 volumes.

The band is a hyper-parameter, so each fold chooses it on its TRAINING volumes only.
"""

from __future__ import annotations

import numpy as np

from .features import DEFAULT, log_spectrum
from .model import load_table

CANDIDATE_BANDS = [(1, 3), (1, 4), (2, 4), (2, 5), (2, 6), (3, 5), (3, 6), (4, 6)]


def band_power(f, band):
    return float(f.reshape(DEFAULT.n_angles, DEFAULT.n_bands)[:, band[0]:band[1]].mean())


def select_band(tables_dir, train_vols):
    """Band whose argmax matches the expert optimum most often on the training volumes."""
    scores = []
    for band in CANDIDATE_BANDS:
        hits, dist = 0, 0
        for v in train_vols:
            lut, F, half = load_table(tables_dir, v)
            rec = [o for o in lut if all(abs(o[a]) <= half[a] for a in range(3))]
            best = max(rec, key=lambda o: band_power(F[lut[o]], band))
            hits += best == (0, 0, 0)
            dist += sum(abs(t) for t in best)
        scores.append((hits, -dist, band))
    hits, negdist, band = max(scores)
    return band, {"hits": hits, "n": len(train_vols), "mean_distance": -negdist / len(train_vols),
                  "all": [(list(b), h, -d / len(train_vols)) for h, d, b in scores]}


class PhysHill:
    """Greedy coordinate ascent on mid-band power, one lattice step at a time.

    Every new setting costs one image; a setting already imaged is remembered, not re-imaged
    (except the final return to the best setting, which must be the current one at stop)."""

    def __init__(self, band, max_passes=20):
        self.band = band
        self.max_passes = max_passes

    def refine(self, sim):
        pos = sim.rel_pos
        cache = {pos: band_power(log_spectrum(sim.image), self.band)}
        last = pos
        for _ in range(self.max_passes):
            improved = False
            for axis in range(3):
                for d in (1, -1):
                    q = list(pos)
                    q[axis] += d
                    q = tuple(q)
                    if q not in cache:
                        cache[q] = band_power(log_spectrum(sim.acquire(*q)), self.band)
                        last = q
                    if cache[q] > cache[pos]:
                        pos, improved = q, True
            if not improved:
                break
        if last != pos:
            sim.acquire(*pos)
        sim.stop()

    def __call__(self, sim):
        self.refine(sim)


class JumpThenPhys:
    """Phase-diversity jump for the coarse correction, then mid-band hill climb to finish exactly."""

    def __init__(self, pd_controller, hill: PhysHill):
        self.pd = pd_controller
        self.hill = hill

    def __call__(self, sim):
        self.pd.coarse_jump(sim)
        self.hill.refine(sim)
