"""Plans that hold up when the dose and blur are a little off.

The nominal planner trusts the model's exact gain and beam blur. In the stress
test a beam 25 % blurrier than modelled took IoU from 0.94 to 0.69. Here the
planner sees a small grid of plausible processes instead of one, and
minimises either

  mean   the average margin loss over the grid, or
  worst  a soft maximum over the grid (log-sum-exp at temperature tau), which
         concentrates on the processes the plan currently handles worst.

Only gain and beam blur are varied. Integer drift is left out on purpose:
averaging over drift smears the plan (see tli/shift.py and the README); drift
is measured with a calibration print instead.

The grid is a generic tolerance (dose +-10 %, blur -10 % .. +30 %), fixed
before any test was run; its width is chosen on validation data only, in
scripts/robust_eval.py.
"""
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from .solver import margin_loss, margin_inverse, DEFAULTS
from .v2 import V2Sim, tw

# The warm start is already near a minimum, so SciPy's default stopping
# tolerances end the run at once; these let it keep improving.
TIGHT = dict(ftol=1e-14, gtol=1e-12)

PRIORS = {
    # name: (gains, blur scales of the effective core)
    'narrow': ((0.95, 1.0, 1.05), (0.95, 1.0, 1.15)),
    'wide': ((0.9, 1.0, 1.1), (0.9, 1.0, 1.3)),
}


def with_blur(s, scale):
    """Settings whose effective core is `scale` times the nominal one."""
    probe = s.probe_fwhm_nm / 2.354820045
    eff = s.effective_core * scale
    return replace(s, core=float(np.sqrt(max(eff ** 2 - probe ** 2, 1e-4))))


def members(s, prior):
    gains, blurs = PRIORS[prior] if isinstance(prior, str) else prior
    return [V2Sim(replace(with_blur(s, b), gain=s.gain * g)) for g in gains for b in blurs]


def robust_inverse(s, target, prior='wide', agg='mean', margin=DEFAULTS['margin'],
                   k=DEFAULTS['k'], lam=DEFAULTS['lam'], tau=0.02, maxiter=200):
    """Optimise one dose map over a grid of processes. Returns (dose, info)."""
    sims = members(s, prior)
    t = np.asarray(target, float)
    x0, _ = margin_inverse([V2Sim(s)], t, margin=margin)  # warm start from the nominal plan
    if agg == 'mean':
        return margin_inverse(sims, t, initial=x0, k=k, margin=margin, lam=lam, maxiter=maxiter, options=TIGHT)

    def fun(x):
        d = x.reshape(t.shape)
        vals, grads = zip(*(margin_loss([m], t, d, k, margin, lam) for m in sims))
        v = np.array(vals)
        w = np.exp((v - v.max()) / tau)
        w /= w.sum()
        soft = v.max() + tau * np.log(np.mean(np.exp((v - v.max()) / tau)))
        return soft, sum(wi * g for wi, g in zip(w, grads)).ravel()

    res = minimize(fun, x0.ravel(), jac=True, method='L-BFGS-B',
                   bounds=[(0.0, tw.CAP)] * t.size, options=dict(maxiter=maxiter, maxcor=20, **TIGHT))
    return np.clip(res.x.reshape(t.shape), 0, tw.CAP), dict(loss=float(res.fun), iterations=int(res.nit))
