"""Split-conformal scaling of a reconstructor's raw per-pixel std.

The scale is fitted on the calibration acquisitions only, separately for bins of the distance to
the nearest measured pixel (so thin gaps and wide bands each get their own factor), such that
1.645 * std covers 90 % of the calibration errors in the bin (the organizer's coverage_90 rule).
"""
from __future__ import annotations

import json

import numpy as np

from . import recon as R

EDGES = np.array([1, 2, 3, 5, 9, 17, 33, 10 ** 9])     # distance bins [1],[2],[3-4],[5-8],[9-16],[17-32],[33+]
Z90 = 1.645


def nearest_distance(mask):
    d_up, d_dn, d_lf, d_rt = R.gap_geometry(mask)
    return np.minimum(np.minimum(d_up, d_dn), np.minimum(d_lf, d_rt))


def dist_bin(mask):
    return np.clip(np.searchsorted(EDGES, nearest_distance(mask), side="right") - 1, 0, len(EDGES) - 2)


def floor_std(raw_std, obs, mask):
    """Raw std never below the quantisation noise of integer data / a tiny share of the spread."""
    meas = obs[~mask]
    q = 0.29 if np.all(meas == np.round(meas)) else 0.0
    return np.maximum(raw_std, max(q, 1e-4 * float(meas.std()) if meas.size else 0.0))


class Calibrator:
    def __init__(self, scale=None, target=0.90):
        self.scale = np.ones(len(EDGES) - 1) if scale is None else np.asarray(scale, float)
        self.target = target
        self._r = [[] for _ in range(len(EDGES) - 1)]

    def add(self, raw_std, abs_err, mask, rng, n=4000):
        """Collect |error| / raw_std samples from one calibration image (random subset of missing pixels)."""
        idx = np.flatnonzero(mask)
        if idx.size > n:
            idx = rng.choice(idx, n, replace=False)
        b = dist_bin(mask).ravel()[idx]
        r = abs_err.ravel()[idx] / np.maximum(raw_std.ravel()[idx], 1e-12)
        for k in range(len(self._r)):
            self._r[k].append(r[b == k])

    def fit(self):
        allr = np.concatenate([np.concatenate(x) if x else np.zeros(0) for x in self._r])
        glob = float(np.quantile(allr, self.target)) / Z90 if allr.size else 1.0
        self.n = []
        for k, x in enumerate(self._r):
            x = np.concatenate(x) if x else np.zeros(0)
            self.n.append(int(x.size))
            # finite-sample conformal quantile; bins with too few samples use the pooled factor
            if x.size >= 200:
                q = min(1.0, self.target * (1 + 1.0 / x.size))
                self.scale[k] = float(np.quantile(x, q)) / Z90
            else:
                self.scale[k] = glob
        self._r = None
        return self

    def apply(self, raw_std, mask):
        return np.where(mask, raw_std * self.scale[dist_bin(mask)], 0.0)

    def to_json(self):
        return dict(edges=EDGES.tolist(), scale=self.scale.tolist(), n=getattr(self, "n", None), target=self.target)

    @classmethod
    def from_json(cls, d):
        c = cls(d["scale"], d.get("target", 0.90))
        c.n = d.get("n")
        return c


def save(cals, path):
    with open(path, "w") as fh:
        json.dump({k: v.to_json() for k, v in cals.items()}, fh, indent=1)


def load(path):
    with open(path) as fh:
        return {k: Calibrator.from_json(v) for k, v in json.load(fh).items()}
