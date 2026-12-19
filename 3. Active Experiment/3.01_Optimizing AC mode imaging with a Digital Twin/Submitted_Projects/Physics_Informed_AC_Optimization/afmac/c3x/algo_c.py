"""Challenge 3, algorithm C: B's window and gain stages, then a constrained, cost-aware
Gaussian-process search of the scan rate.

The rate is one dimension, so the GP is small: x = ln(rate), two GP constraint models
  g1 = ln(tr_rt / tr_limit)                      (<= 0 is acceptable)
  g2 = ln(0.85 * relief_ref / relief)            (<= 0; only if the reference relief >= 3 nm)
with Matern-5/2 kernels (length scale by maximum likelihood on a small grid, noise fixed),
plus a hard boundary: a measured line that failed on attractive coverage, force or
oscillation makes every rate at or above it infeasible (the failure modes grow with speed).

Next rate = argmax over a grid of  (rate - best_ok) * P(feasible) / cost(rate), with
cost = 1/rate + 0.5 s (one line of instrument time plus a fixed switching cost), among
rates above the best measured good one with P(feasible) >= p_min.  When the best expected gain
is below 5 % of best_ok it hands over to bisection; it stops when the bracket hi/lo <= 1.25
is closed or at the budget.

Fallback: B's geometric bisection whenever there are fewer than 2 fidelity observations,
the GP fit fails, or no rate qualifies.  The final rate is chosen from MEASURED good rates
only (0.9 x the fastest), never from a prediction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from afmac.c3x import algo_b

NM = 1e-9
HARD = math.log(2.0)


@dataclass
class Config(algo_b.Config):
    p_min: float = 0.7
    switch_cost: float = 0.5
    stop_gain: float = 0.05
    noise: float = 0.05
    n_grid: int = 200


def _matern52(a, b, ell):
    d = np.abs(a[:, None] - b[None, :]) / ell
    s5 = math.sqrt(5.0) * d
    return (1 + s5 + 5.0 / 3.0 * d ** 2) * np.exp(-s5)


class GP1:
    """Zero-mean-after-linear-trend GP in one dimension (numpy only)."""

    def __init__(self, noise=0.05):
        self.noise = noise

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        A = np.vstack([np.ones_like(x), x]).T
        self.beta = np.linalg.lstsq(A, y, rcond=None)[0] if x.size >= 2 else np.array([y.mean(), 0.0])
        res = y - A @ self.beta
        self.sf = max(float(np.std(res)), 0.1)
        best = None
        for ell in (0.3, 0.5, 0.8, 1.2, 2.0):
            K = self.sf ** 2 * _matern52(x, x, ell) + self.noise ** 2 * np.eye(x.size)
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                continue
            al = np.linalg.solve(L.T, np.linalg.solve(L, res))
            nll = 0.5 * res @ al + np.log(np.diag(L)).sum()
            if best is None or nll < best[0]:
                best = (nll, ell, L, al)
        if best is None:
            raise np.linalg.LinAlgError("no length scale gave a positive-definite kernel")
        _, self.ell, self.L, self.alpha = best
        self.x = x
        return self

    def predict(self, xs):
        xs = np.asarray(xs, float)
        ks = self.sf ** 2 * _matern52(xs, self.x, self.ell)
        mu = self.beta[0] + self.beta[1] * xs + ks @ self.alpha
        v = np.linalg.solve(self.L, ks.T)
        var = np.maximum(self.sf ** 2 - (v ** 2).sum(0), 1e-12)
        return mu, np.sqrt(var)


def _phi(z):
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def constraints(s, ref, cfg):
    lim = max(cfg.tr_factor * ref["tr_rt"], ref["tr_rt"] + cfg.tr_add)
    g1 = math.log(max(s["tr_rt"], 1e-13) / lim)
    g2 = math.log(cfg.relief_keep * ref["p2p"] / max(s["p2p"], 1e-13)) if ref["p2p"] >= cfg.relief_min else None
    return g1, g2


def propose(obs, ref, cfg, lo, hard_bad):
    """obs: list of (rate, line stats) of the speed stage (+ the reference at its rate);
    a line marked ``_hard`` failed on coverage, force or oscillation.
    Returns (rate, info) or (None, reason)."""
    xs = np.array([math.log(r) for r, _ in obs])
    if xs.size < 2:
        return None, "fewer than 2 observations"
    g = [constraints(s, ref, cfg) for _, s in obs]
    # a hard failure (coverage / force / oscillation) enters the fidelity model as at least
    # twice the limit, so the GP learns the boundary instead of creeping up to it
    g = [(max(a, HARD) if s.get("_hard") else a, b) for (a, b), (_, s) in zip(g, obs)]
    try:
        m1 = GP1(cfg.noise).fit(xs, [a for a, _ in g])
        m2 = GP1(cfg.noise).fit(xs, [b for _, b in g]) if g[0][1] is not None else None
    except (np.linalg.LinAlgError, ValueError) as e:
        return None, f"GP fit failed: {e}"
    top = min(10.0, hard_bad / 1.02 if hard_bad else 10.0)
    if top <= lo * 1.02:
        return None, "bracket closed"
    grid = np.exp(np.linspace(math.log(lo * 1.02), math.log(top), cfg.n_grid))
    mu1, s1 = m1.predict(np.log(grid))
    p = _phi(-mu1 / s1)
    if m2 is not None:
        mu2, s2 = m2.predict(np.log(grid))
        p = p * _phi(-mu2 / s2)
    gain = (grid - lo) * p / (1.0 / grid + cfg.switch_cost)
    gain[p < cfg.p_min] = -1
    k = int(np.argmax(gain))
    if gain[k] <= 0:
        return None, "no rate with P(feasible) >= p_min"
    if (grid[k] - lo) * p[k] < cfg.stop_gain * lo:
        return None, "expected gain below the stop threshold"
    return float(grid[k]), dict(p=float(p[k]), ell=m1.ell)


def speed_search(ctx, budget, cfg, ref, log=print):
    rate0 = ref["rate"]
    lo, hi, steps, obs = rate0, None, [], [(rate0, ref)]
    used = set()
    while budget.left() > 0:
        rate, info = propose(obs, ref, cfg, lo, hi)
        source = "gp"
        if rate is None:
            if info == "bracket closed":
                break
            source = f"fallback ({info})"
            if hi is None:
                rate = min(lo * (cfg.speed_first if lo == rate0 else cfg.speed_factor), 10.0)
            elif hi / lo > cfg.bracket:
                rate = math.sqrt(lo * hi)
            else:
                break
            if rate <= lo * 1.001:
                break
        s = yield from algo_b.measure(ctx, budget, cfg, ref=ref, rate=rate)
        reasons = algo_b.why(s, cfg, ref, fid=True)
        steps.append(algo_b.step(ctx, rate, s, reasons, source=source,
                                 **({"p": info["p"]} if isinstance(info, dict) else {})))
        n0 = len(steps)
        reasons = yield from algo_b.remedy(ctx, budget, cfg, ref, rate, reasons, used, steps)
        if len(steps) > n0 and not reasons:
            obs = [(rate0, ref)]          # the constraint models were for the old r / gain: start over
            s = None
        if not reasons:
            lo = max(lo, rate)
            if s is not None:
                obs.append((rate, s))
            if rate >= 10.0 - 1e-9:
                break
        elif set(reasons) - {"fidelity"}:
            hi = rate if hi is None else min(hi, rate)       # hard failure: everything above is out
            obs.append((rate, {**s, "_hard": True}))
        else:
            hi = rate if hi is None else min(hi, rate)
            obs.append((rate, s))
        if hi is not None and hi / lo <= cfg.bracket:
            break
    return lo, hi, steps


def procedure(cfg: Config | None = None, log=print):
    cfg = cfg or Config()

    def proc(ctx):
        budget = algo_b.Budget(cfg.budget)
        w = yield from algo_b.window(ctx, budget, cfg, log)
        if not w["feasible"]:
            yield ctx.set(A0=w["A0"], r=w["r"])
            return dict(feasible=False, A0=w["A0"], r=w["r"], gain=ctx.gain, rate=ctx.lines[0]["rate"],
                        reason="no clean attractive operating point", tuning_lines=budget.used,
                        tuning_sim_seconds=sum(s["sim_seconds"] for s in ctx.lines))
        gain, ref, ginfo = yield from algo_b.gain_steps(ctx, budget, cfg, w)
        lo, hi, steps = yield from speed_search(ctx, budget, cfg, ref, log)
        out = algo_b.finish(ctx, cfg, w, gain, lo, hi, steps, ginfo, budget)
        log(f"  C3C: fastest good {lo:.2f} Hz (first bad {hi}), final {out['rate']:.2f} Hz")
        return out
    return proc
