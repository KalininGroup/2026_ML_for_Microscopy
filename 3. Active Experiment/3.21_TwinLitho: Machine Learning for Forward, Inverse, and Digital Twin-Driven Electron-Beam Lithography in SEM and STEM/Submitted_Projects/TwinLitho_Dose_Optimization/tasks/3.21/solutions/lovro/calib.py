"""Closed-loop process calibration: one test exposure on the (unknown) process, observe the developed pattern,
fit gain, core width and drift, then replan on the fitted twin. Only the binary developed mask is observed."""
import numpy as np
from dataclasses import replace
from scipy.optimize import minimize
from solver import TwinLitho, geometry


def calibration_pattern(size=80, pitch=0.5):
    """A 5 x 5 grid of squares: widths 2-8 px against doses 1.2-4: which ones print, and how big, measures gain and
    core width; where they print measures the drift. Kept away from the field edge."""
    dose = np.zeros((size, size))
    widths = [2, 3, 4, 6, 8]; levels = [1.2, 1.6, 2.2, 3.0, 4.0]
    for i, cy in enumerate(range(10, 75, 14)):
        for j, cx in enumerate(range(10, 75, 14)):
            w = widths[j]; h0 = cy - w // 2; x0 = cx - w // 2
            dose[h0:h0 + w, x0:x0 + w] = levels[i]
    return dose


def fit_process(nominal, dose_cal, observed, drift_range=6):
    """Maximum-likelihood (soft development) fit of gain, core, and integer drift to an observed binary mask."""
    obs = observed.astype(float)
    best = None
    def nll(theta, dx, dy):
        g, core = theta
        if not (0.3 < g < 3 and 0.2 < core < 5):
            return 1e9
        tw = TwinLitho(replace(nominal, gain=g, core=core, dx=dx, dy=dy))
        e = tw.forward(dose_cal)
        z = 20 * (e - 1)
        return float(np.mean(np.logaddexp(0, z) - obs * z))   # BCE with logits
    # drift first, at nominal gain/core (positions are what drift changes)
    cands = []
    for dx in range(nominal.dx - drift_range, nominal.dx + drift_range + 1):
        for dy in range(nominal.dy - drift_range, nominal.dy + drift_range + 1):
            cands.append((nll((nominal.gain, nominal.core), dx, dy), dx, dy))
    cands.sort()
    for _, dx, dy in cands[:5]:
        r = minimize(nll, [nominal.gain, nominal.core], args=(dx, dy), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=300))
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x, dx, dy)
    _, (g, core), dx, dy = best
    return replace(nominal, gain=float(g), core=float(core), dx=int(dx), dy=int(dy))


if __name__ == "__main__":
    from solver import PRESETS
    process = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1)
    true = replace(process, dx=4, dy=0, gain=0.87, core=1.35)
    dc = calibration_pattern()
    obs = TwinLitho(true).forward(dc) >= 1
    print("fitted:", fit_process(process, dc, obs), "\ntrue:  ", true)
    # a few random hidden processes, to show it is not tuned to the published shift
    rng = np.random.default_rng(11)
    for _ in range(5):
        t = replace(process, gain=float(rng.uniform(0.75, 1.25)), core=float(rng.uniform(0.8, 1.6)), dx=int(rng.integers(-2, 7)), dy=int(rng.integers(-4, 3)))
        f = fit_process(process, dc, TwinLitho(t).forward(dc) >= 1)
        print("true g %.3f core %.3f d(%d,%d) | fit g %.3f core %.3f d(%d,%d)" % (t.gain, t.core, t.dx, t.dy, f.gain, f.core, f.dx, f.dy))
