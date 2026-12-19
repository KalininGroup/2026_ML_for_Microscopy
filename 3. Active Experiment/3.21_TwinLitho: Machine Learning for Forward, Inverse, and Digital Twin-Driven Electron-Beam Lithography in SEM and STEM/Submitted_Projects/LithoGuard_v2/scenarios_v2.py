"""Predeclared simulation scenario families for the v2 benchmark.

All scenarios are synthetic. The "truth" simulator can be *out of model*: it
supports sub-pixel (fractional) drift, which the planner's twin cannot
represent, so it tests behaviour under model misspecification.

Scenario families and their sampling ranges were fixed before running the
v2 benchmark (see RESEARCH_SUMMARY.md); seeds are deterministic.
"""
from dataclasses import dataclass, replace, field
import numpy as np
from scipy.ndimage import shift as subpixel_shift
from twinlitho import Process, TwinLitho

PRIOR = Process(dx=2, dy=-1)


@dataclass(frozen=True)
class Truth:
    """Hidden evaluator-side process. frac_dx/frac_dy add sub-pixel drift."""
    process: Process
    noise: float
    frac_dx: float = 0.0
    frac_dy: float = 0.0

    def forward(self, dose):
        t = TwinLitho(self.process)
        e = t.forward(dose)
        if self.frac_dx or self.frac_dy:
            e = subpixel_shift(e, (self.frac_dy, self.frac_dx), order=3, mode="constant", cval=0.0)
        return e

    def observe(self, dose, rng):
        return self.forward(dose) + rng.normal(0, self.noise, np.shape(dose))

    def describe(self):
        p = self.process
        return dict(dx=p.dx + self.frac_dx, dy=p.dy + self.frac_dy, gain=p.gain, core=p.core,
                    fraction=p.fraction, halo=p.halo, noise=self.noise)


# The four v1 conditions, unchanged (same noise levels as run_calibration.py).
V1_CONDITIONS = [
    ("Official shift", Truth(replace(PRIOR, dx=4, dy=0, gain=.87, core=1.35), .04)),
    ("Opposite drift", Truth(replace(PRIOR, dx=0, dy=-3, gain=1.11, core=.94), .06)),
    ("Gain loss + blur", Truth(replace(PRIOR, dx=3, dy=-2, gain=.78, core=1.52), .08)),
    ("Mismatched halo", Truth(replace(PRIOR, dx=1, dy=1, gain=.92, core=1.25, fraction=.26), .08)),
]


def _random_truth(rng, noise_range, out_of_model=False):
    p = replace(PRIOR,
                dx=int(rng.integers(-1, 6)), dy=int(rng.integers(-4, 3)),
                gain=float(rng.uniform(.75, 1.15)), core=float(rng.uniform(.85, 1.6)),
                fraction=float(rng.uniform(.10, .30)))
    fdx = fdy = 0.0
    if out_of_model:
        p = replace(p, halo=float(rng.uniform(9.5, 17.5)))
        fdx, fdy = float(rng.uniform(-.5, .5)), float(rng.uniform(-.5, .5))
    return Truth(p, float(rng.uniform(*noise_range)), fdx, fdy)


FAMILIES = {
    # name: (seed, noise range, out_of_model)
    "In-model random": (7001, (.03, .10), False),
    "High noise": (7002, (.15, .30), False),
    "Out-of-model (sub-pixel drift, halo width)": (7003, (.03, .10), True),
}


def family_truths(name, n):
    seed, noise, oom = FAMILIES[name]
    rng = np.random.default_rng(seed)
    return [_random_truth(rng, noise, oom) for _ in range(n)]


GEOMETRY_FAMILIES = ("lines", "dots", "rings", "bowtie")


def geometry_cases(index, per_truth=3):
    """Held-out geometries for truth #index: rotate through families, seeds >= 300
    (disjoint from the regressor-training seeds 0-11 and v1 test seeds 100-103/200-207)."""
    out = []
    for j in range(per_truth):
        k = index * per_truth + j
        out.append((GEOMETRY_FAMILIES[k % 4], 300 + k))
    return out


# ----------------------------------------------------------------------------- drifting beam
@dataclass(frozen=True)
class DriftingTruth:
    """Process whose drift moves over time: d(t) = d0 + v*t + random walk.
    Time is in abstract 'steps' (one diagnostic or write per step)."""
    base: Truth
    vx: float
    vy: float
    jitter: float
    walk: tuple = ()   # precomputed cumulative random-walk offsets for t = 0..len-1

    def at(self, t):
        p = self.base.process
        wx, wy = self.walk[t] if self.walk else (0.0, 0.0)
        x = p.dx + self.base.frac_dx + self.vx * t + wx
        y = p.dy + self.base.frac_dy + self.vy * t + wy
        ix, iy = int(np.round(x)), int(np.round(y))
        return Truth(replace(p, dx=ix, dy=iy), self.base.noise, x - ix, y - iy)


def drifting_truths(n, seed=7004, steps=4):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        base = _random_truth(rng, (.03, .10), out_of_model=False)
        speed, ang = rng.uniform(.4, 1.2), rng.uniform(0, 2 * np.pi)
        jitter = 0.15
        steps_xy = rng.normal(0, jitter, (steps, 2))
        steps_xy[0] = 0
        walk = tuple(map(tuple, np.cumsum(steps_xy, axis=0)))
        out.append(DriftingTruth(base, float(speed * np.cos(ang)), float(speed * np.sin(ang)), jitter, walk))
    return out

DRIFT_FAMILY = "Drifting beam (write 2 steps after first diagnostic)"
