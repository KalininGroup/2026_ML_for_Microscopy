"""Algorithm C: hybrid probabilistic search (the brief's "D" folded into C).

Pure Bayesian optimisation over (A0, r) cannot start from nothing here: the repulsive
region is a corner above the critical amplitude, and every point below it is the same
"attractive" class, so a GP started on a space-filling design spends its budget learning
one class (the C1 comparison also showed that C was never better than B's deterministic
search).  C therefore:

1. runs B's critical-amplitude ladder and bisection, and B's upward setpoint walk at the
   lowest repulsive amplitude (both classes are then observed near the boundary);
2. fits a GP to the phase margin and a GP to ln(peak force) of the settled lines;
3. proposes up to ``bo_points`` points by constrained expected improvement: the expected
   decrease of ln(force) below the best stable measured point, times P(margin >= m_req),
   only where P >= p_min, within a trust region around measured stable points, and not
   on a measured setting;
4. falls back to B's low-r points when a model cannot be fitted or nothing qualifies;
5. selects among MEASURED stable points only (B's ``finish``: hysteresis and gain checks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from afmac.c2x import algo_b, gp

NM = 1e-9


@dataclass
class Config(algo_b.Config):
    bo_points: int = 4
    p_min: float = 0.8
    trust_lnA: float = 0.12
    trust_r: float = 0.15
    nu: float = 2.5
    n_grid: int = 600
    ei_min: float = 1e-3


def _settled(lines, gain):
    return [s for s in lines if not s["changed"] and abs(s["gain"] - gain) < 1e-9]


def propose(ctx, cands, cfg, miss, rng):
    """One proposal (A0, r, info) or (None, None, reason)."""
    data = _settled(ctx.lines, cfg.g_tune)
    ok = algo_b.select(cands, cfg)
    if not ok:
        return None, None, "no stable point to anchor a trust region"
    A = np.array([s["A0"] for s in data])
    R = np.array([s["r"] for s in data])
    M = np.array([s["margin"] for s in data])
    rep = np.array([s["nonrep"] == 0 for s in data])
    if rep.sum() < 3 or (~(M >= cfg.m_req)).sum() < 1:
        return None, None, "fewer than 3 repulsive lines or one class only"
    box = gp.Box(A.min() * 0.8, A.max() * 1.4)
    try:
        mg = gp.MarginGP(box, cfg.nu).fit(A, R, M)
        fg = gp.ForceGP(box, cfg.nu).fit(A[rep], R[rep], [s["fmax"] for s, q in zip(data, rep) if q])
    except Exception as e:  # noqa: BLE001
        return None, None, f"model fit failed: {e}"
    pts = []
    for _ in range(cfg.n_grid):
        c = ok[rng.integers(len(ok))]
        a = c["A0"] * math.exp(rng.uniform(-cfg.trust_lnA, cfg.trust_lnA))
        r = float(np.clip(c["r"] + rng.uniform(-cfg.trust_r, cfg.trust_r), 0.05, 0.9))
        if miss is not None and a < miss * 1.02:
            continue
        if any(abs(math.log(a / s["A0"])) < 0.02 and abs(r - s["r"]) < 0.0125 for s in ctx.lines):
            continue
        pts.append((a, r))
    if not pts:
        return None, None, "no candidate in the trust region"
    pa, pr = np.array(pts).T
    p = mg.p_stable(pa, pr, cfg.m_req)
    mu, sd = fg.predict(pa, pr)
    best = math.log(min(c["fmax"] for c in ok))
    acq = gp.constrained_ei(mu, sd, best, p)
    acq[p < cfg.p_min] = 0.0
    i = int(np.argmax(acq))
    if acq[i] < cfg.ei_min:
        return None, None, "expected improvement below threshold"
    mm, ms = mg.predict(pa[i:i + 1], pr[i:i + 1])
    return pa[i], pr[i], dict(p_stable=float(p[i]), pred_margin=float(mm[0]), pred_margin_sd=float(ms[0]),
                              pred_lnf=float(mu[i]), pred_lnf_sd=float(sd[i]), acq=float(acq[i]))


def procedure(cfg: Config, log=print):
    def proc(ctx):
        rng = np.random.default_rng(0)
        budget = algo_b.Budget(cfg.budget)
        hit, miss, info = yield from algo_b.critical_amplitude(ctx, budget, cfg, log)
        if hit is None:
            return dict(feasible=False, A0=miss, r=cfg.r_probe, gain=cfg.g_tune, rate=ctx.rate,
                        lines=budget.used, **info)
        info = dict(A_c_hit=hit, A_c_miss=miss)
        cands, A = [], hit
        for k in range(cfg.climbs + 1):                  # as B: climb until a stable point exists
            cands += yield from algo_b.setpoint_map(ctx, budget, cfg, A, down=False, log=log)
            if algo_b.select(cands, cfg) or budget.left() <= cfg.reserve + 4:
                break
            A *= cfg.a_second
        bo, fallbacks = [], []
        for _ in range(cfg.bo_points):
            if budget.left() < cfg.reserve + 2:
                break
            a, r, extra = propose(ctx, cands, cfg, miss, rng)
            if a is None:
                fallbacks.append(extra)
                break
            s = yield from algo_b.move(ctx, budget, float(a), float(r), cfg.g_tune)
            c = algo_b._cand(s, "bo")
            c.update(extra)
            c["measured_margin"] = s["margin"]
            cands.append(c)
            bo.append(c)
        if fallbacks and budget.left() > cfg.reserve + 2:
            A_low = algo_b.select(cands, cfg)[0]["A0"] if algo_b.select(cands, cfg) else hit
            for r in cfg.r_down:
                if budget.left() <= cfg.reserve + 2:
                    break
                s = yield from algo_b.move(ctx, budget, A_low, r, cfg.g_tune)
                cands.append(algo_b._cand(s, "low-r (fallback)"))
        res = yield from algo_b.finish(ctx, budget, cfg, cands, info, log)
        if not res["feasible"]:
            res.update(A0=hit, r=cfg.r_probe, gain=cfg.g_tune, rate=ctx.rate, lines=budget.used)
        res.update(bo=bo, fallbacks=fallbacks)
        return res
    return proc
