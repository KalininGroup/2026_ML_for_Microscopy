"""Time-course shape of a per-frame signal: flat, one step (a knob), or a trend (dose).
[new; change-point detection from process control, after the team plan] With 5 points this is coarse, so the
function returns the numbers behind the choice (step size, scatter, trend slope) as well as the choice.
"""
import numpy as np


def shape(y, sigma=None):
    """y: values at frames 0..n-1. sigma: measurement noise of one value if known (else estimated from the
    best model's residual, floored at 2% of the range so a perfect fit doesn't give infinite evidence).

    Returns dict:
      model        'flat' | 'step' | 'trend'  (lowest BIC)
      onset        first frame after the best step (step model), else -1
      step         signed mean(after) - mean(before) of the best step
      step_frac    |step| / total range of y (1 = all change in one jump)
      scatter      residual sd within the two step segments
      step_contrast |step| / (scatter + sigma0)
      slope        linear-trend slope per frame;  trend_r2  its R²
      persist      for the best step: does it stay? min over after-frames of (y - before mean)*sign / |step|
      bic_flat, bic_step, bic_trend
    """
    y = np.asarray(y, float)
    n = len(y)
    k = np.arange(n)
    rng = float(np.ptp(y)) + 1e-12
    best = None
    for o in range(1, n):
        a, b = y[:o], y[o:]
        rss = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if best is None or rss < best[0]:
            best = (rss, o, b.mean() - a.mean(), a.mean())
    rss_step, onset, step, before = best
    rss_flat = ((y - y.mean()) ** 2).sum()
    A = np.stack([np.ones(n), k], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rss_trend = ((A @ coef - y) ** 2).sum()
    s2 = sigma ** 2 if sigma else max(min(rss_step, rss_trend) / max(n - 3, 1), (0.02 * rng) ** 2)
    bic = {m: r / s2 + p * np.log(n) for m, r, p in (("flat", rss_flat, 1), ("step", rss_step, 3),
                                                       ("trend", rss_trend, 2))}
    model = min(bic, key=bic.get)
    scatter = float(np.sqrt(rss_step / max(n - 2, 1)))
    after = y[onset:]
    persist = float(np.min((after - before) * np.sign(step)) / (abs(step) + 1e-12))
    return dict(model=model, onset=onset if model == "step" else -1, step=float(step),
                step_frac=float(abs(step) / rng), scatter=scatter,
                step_contrast=float(abs(step) / (scatter + (sigma or 0.02 * rng))), slope=float(coef[1]),
                trend_r2=float(1 - rss_trend / (rss_flat + 1e-12)), persist=persist,
                bic_flat=float(bic["flat"]), bic_step=float(bic["step"]), bic_trend=float(bic["trend"]))


def onset_jump(x):
    """Largest 'appears and stays' jump: max over o of min(x[o:]) - max(x[:o]); returns (jump, o)."""
    x = np.asarray(x, float)
    return max((float(x[o:].min() - x[:o].max()), o) for o in range(1, len(x)))
