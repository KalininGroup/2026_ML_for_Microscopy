"""Closed loop: print a test pattern, measure the process, then plan robustly.

1. Expose a fixed calibration pattern (lines of three widths and a dot row)
   twice, at a low and a high uniform dose, on the real (here: hidden)
   process, and look at what developed. Two doses separate a dose error from
   a blur error, which a single threshold print cannot tell apart.
2. Fit the v2 model's drift (whole pixels), gain and beam blur so that it
   reproduces both developed prints (best mean IoU over a grid).
3. Plan for the fitted process, either with the nominal margin solver or
   with the robust planner around the fitted values, which covers what the
   fit cannot see (sub-pixel drift, diffusion, noise, fit error).
"""
from dataclasses import replace

import numpy as np

from .robust import robust_inverse, with_blur
from .shift import calibration_pattern
from .solver import margin_inverse
from .v2 import V2Sim, tw

CAL_DOSES = (1.3, 2.2)


def test_prints(develop_on_real_process):
    """The two calibration exposures and what the real process printed for each."""
    pat = calibration_pattern(tw.N, tw.PITCH)
    doses = [pat * d for d in CAL_DOSES]
    return doses, [np.asarray(develop_on_real_process(d), bool) for d in doses]


def fit(nominal, doses, observed, drift=5,
        gains=np.linspace(0.8, 1.2, 17), blurs=np.linspace(0.8, 1.6, 17)):
    """Grid fit of (dx, dy, gain, blur scale) to the observed prints. Returns (settings, IoU)."""
    obs = [np.asarray(o, bool) for o in observed]
    best = (-1.0, None)
    for b in blurs:
        m = tw.Model(replace(with_blur(nominal, b), gain=1.0, dx=0, dy=0))
        blurred = [m.blur(d) for d in doses]              # unshifted, unit gain
        for g in gains:
            for dx in range(nominal.dx - drift, nominal.dx + drift + 1):
                for dy in range(nominal.dy - drift, nominal.dy + drift + 1):
                    score = 0.0
                    for e, o in zip(blurred, obs):
                        p = tw.shift(e, dx, dy, g) >= 1
                        u = np.count_nonzero(p | o)
                        score += np.count_nonzero(p & o) / u if u else 1.0
                    score /= len(obs)
                    if score > best[0] + 1e-12:
                        best = (score, (dx, dy, float(g), float(b)))
    dx, dy, g, b = best[1]
    return replace(with_blur(nominal, b), dx=dx, dy=dy, gain=nominal.gain * g), best[0]


def plan(nominal, target, develop_on_real_process, robust=None, **kw):
    """Calibrate on the real process, then plan. `robust` is None or a robust_inverse prior name."""
    doses, observed = test_prints(develop_on_real_process)
    s_fit, _ = fit(nominal, doses, observed)
    if robust is None:
        return margin_inverse([V2Sim(s_fit)], target)[0], s_fit
    return robust_inverse(s_fit, target, prior=robust, **kw)[0], s_fit
