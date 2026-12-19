"""LithoGuard v2 autonomous experiment policy (simulation only).

The policy decides what to measure and how to plan, using only simulated
diagnostic observations, the known coupon designs and a nominal prior.
It never receives the true process, the true drift trajectory or the score of
the final write.

Budget: at most two diagnostic exposures (time steps t=0 and t=1) and one
write at ``write_time``.

Steps
1. Diagnose at t=0 with the fiducial coupon; fit the sub-pixel twin.
2. Choose the second coupon by D-optimal design score (Fisher information for
   gain, core width and halo fraction) at the current estimate; diagnose at t=1.
3. Drift-change test: compare drifts from the two diagnostics. If the change is
   larger than 3 combined standard deviations (bootstrap + a declared floor),
   the beam is declared drifting and the drift at write time is linearly
   extrapolated with propagated uncertainty. Otherwise both diagnostics are
   fitted jointly as one static process.
4. Plan two candidates (nominal at the predicted twin; robust over a
   drift/parameter ensemble) and select the one with higher expected IoU under
   an independent evaluation ensemble drawn from the same predictive
   distribution (decision-theoretic selection, no ground truth).

Declared prior assumptions (not tuned on the benchmark outcome):
constant drift velocity over the short window, plus random-walk jitter with
prior standard deviation ``JITTER_PRIOR`` px per step, and a floor of
``DRIFT_FLOOR`` px on drift estimation error.
"""
from dataclasses import replace
import numpy as np
from calibration_v2 import (calibrate_subpixel, posterior_subpixel, make_twin, COUPONS,
                            design_score, expected_iou_twins, ensemble_from_samples)
from lithoguard import optimize

JITTER_PRIOR = 0.20   # px per step (declared prior; generator uses 0.15)
DRIFT_FLOOR = 0.05    # px
Z_THRESHOLD = 3.0


def drift_of(est):
    p, fx, fy = est
    return np.array([p.dx + fx, p.dy + fy])


def with_drift(est, x, y):
    p, _, _ = est
    ix, iy = int(np.round(x)), int(np.round(y))
    return (replace(p, dx=ix, dy=iy), float(x - ix), float(y - iy))


def drift_std(samples):
    if len(samples) < 2:
        return np.zeros(2)
    return np.std([drift_of(s) for s in samples], axis=0, ddof=1)


def drift_ensemble(center, sigma, samples=(), rng=None, n=0):
    """Ensemble around a predicted drift. If rng/n given, draw n random members
    (evaluation ensemble); otherwise use the deterministic +-sigma axis points
    (planning ensemble). Non-drift parameters cycle through bootstrap samples."""
    cx, cy = drift_of(center)
    pool = list(samples) or [center]
    if rng is None:
        offs = [(sigma[0], 0), (-sigma[0], 0), (0, sigma[1]), (0, -sigma[1])]
    else:
        offs = [tuple(rng.normal(0, sigma)) for _ in range(n)]
    return [with_drift(pool[i % len(pool)], cx + ox, cy + oy) for i, (ox, oy) in enumerate(offs)]


def plan_candidates(target, center, members):
    nominal = optimize(target, make_twin(center), robust=False)
    models = [(make_twin(center), 0.4)] + [(make_twin(m), 0.6 / len(members)) for m in members]
    robust = optimize(target, make_twin(center), models=models)
    return {"nominal": nominal, "robust": robust}


def run_policy(target, acquire, prior, write_time=2, n_boot=6, seed=0, second_diagnostic=True):
    """acquire(t, coupon_dose) -> simulated noisy exposure (the only access to the truth).
    Returns (dose, log dict)."""
    log = {"diagnostics": []}
    d0 = COUPONS["fiducial"]()
    o0 = acquire(0, d0)
    e0, i0 = calibrate_subpixel(d0, o0, prior)
    s0, _ = posterior_subpixel(d0, o0, prior, n=n_boot, seed=seed, estimate=e0, info=i0)
    log["diagnostics"].append(dict(t=0, coupon="fiducial", drift=drift_of(e0).tolist(),
                                   misfit_ratio=i0["misfit_ratio"]))
    center, samples, sigma = e0, s0, np.hypot(drift_std(s0), DRIFT_FLOOR)
    if second_diagnostic:
        scores = {k: design_score(f(), e0[0], [d0], i0["noise_sigma"]) for k, f in COUPONS.items()}
        choice = max(scores, key=scores.get)
        d1 = COUPONS[choice]()
        o1 = acquire(1, d1)
        e1, i1 = calibrate_subpixel(d1, o1, prior)
        s1, _ = posterior_subpixel(d1, o1, prior, n=n_boot, seed=seed + 1, estimate=e1, info=i1)
        log["diagnostics"].append(dict(t=1, coupon=choice, design_scores=scores,
                                       drift=drift_of(e1).tolist(), misfit_ratio=i1["misfit_ratio"]))
        sd0 = np.hypot(drift_std(s0), DRIFT_FLOOR)
        sd1 = np.hypot(drift_std(s1), DRIFT_FLOOR)
        delta = drift_of(e1) - drift_of(e0)
        z = np.abs(delta) / np.sqrt(sd0 ** 2 + sd1 ** 2)
        drifting = bool(np.any(z > Z_THRESHOLD))
        log["drift_test"] = dict(delta=delta.tolist(), z=z.tolist(), drifting=drifting)
        if drifting:
            k = (write_time - 1) / 1.0
            pred = drift_of(e1) + k * delta
            # Var(d1 + k(d1-d0)) = (1+k)^2 var1 + k^2 var0, plus random walk over k steps
            sigma = np.sqrt((1 + k) ** 2 * sd1 ** 2 + k ** 2 * sd0 ** 2 + k * JITTER_PRIOR ** 2)
            center, samples = with_drift(e1, *pred), [with_drift(s, *pred) for s in s1]
        else:
            # Static: joint fit of both diagnostics (more data for gain/core/fraction).
            ej, ij = calibrate_subpixel([d0, d1], [o0, o1], prior)
            sj, _ = posterior_subpixel([d0, d1], [o0, o1], prior, n=n_boot, seed=seed + 2,
                                       estimate=ej, info=ij)
            center, samples = ej, sj
            sigma = np.hypot(drift_std(sj), DRIFT_FLOOR)
    log["predicted_drift"] = drift_of(center).tolist()
    log["drift_sigma"] = np.asarray(sigma).tolist()
    members = drift_ensemble(center, sigma, samples)
    cands = plan_candidates(target, center, members)
    rng = np.random.default_rng(seed + 99)
    eval_twins = [make_twin(m) for m in drift_ensemble(center, sigma, samples, rng=rng, n=12)]
    scores = {k: expected_iou_twins(v, target, eval_twins) for k, v in cands.items()}
    choice = max(scores, key=lambda k: scores[k][0])
    log["candidates"] = {k: dict(expected_iou=v[0], worst_iou=v[1]) for k, v in scores.items()}
    log["choice"] = choice
    log["n_diagnostics"] = len(log["diagnostics"])
    log["estimate"] = dict(gain=center[0].gain, core=center[0].core, fraction=center[0].fraction)
    return cands[choice], log, dict(center=center, sigma=sigma, samples=samples, eval_twins=eval_twins,
                                    candidates=cands)
