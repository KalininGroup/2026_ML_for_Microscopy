"""Algorithm C (v2): B's safe exploration, then Gaussian-process refinement for Challenge 1.

v1 (algo_c_v1.py) searched (A0, r) from a single gentle pilot with a GP force bound. In the
live smoke test (results/c1x/smoke_v1) the pilot forces sat near the margin, the force GP
then allowed only r >= 0.9, and C never reached a useful tracking reserve. The twin's peak
force is also not smooth in (A0, r): it jumps by up to 3.3x within one 0.1 setpoint step. So
v2 lets the deterministic rules gather the data, and uses the models only where they can add
something, at the same total line budget as B:

1. exploration: B's (algo_b.explore), keeping ``bo_lines`` lines in reserve;
2. refinement: up to ``bo_lines`` lines chosen by plug-in expected improvement of the frozen
   quality loss (GP on ln loss over ln A0, r and reserve/relief; Matern 5/2 + noise). A
   candidate must
   * lie in the safe expansion of a verified line p: either gentler in r with A0 at most
     1.45 p.A0 and 1.45 p.F under the margin (B's rung rule), or at most 0.05 lower in r
     with A0 not above p.A0 and 3.5 p.F under the cap (B's step rule);
   * have a force upper bound exp(mu + 2 sigma) under B's acceptance limit (GP on ln force,
     physics prior mean);
   * not be banned or a repeat of a measured setting;
3. choice: the verified, not flattened setting with the lowest *posterior mean* loss (not
   A's reserve rule); then B's settle, gain stage and verification.

If a model cannot be fitted or no candidate is safe, C goes straight to the choice (and if
the quality model fails there too, to B's rule).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from afmac.challenges import amplitude_ladder
from afmac.c1x import algo_b, gp, quality, safety
from afmac.c1x.algo_b import flog, limit, measure, move_amplitude, relief_of

NM, NN = 1e-9, 1e-9


@dataclass
class Config(algo_b.Config):
    bo_lines: int = 6
    beta: float = 2.0
    nu: float = 2.5
    physics_mean: bool = True
    reserve_feature: bool = True
    n_candidates: int = 600
    seed: int = 0


def _safe_expansion(cA, cr, ver, ledger, cfg, lim, floor):
    ok = np.zeros(len(cA), bool)
    for p in ver:
        gentler = (cr >= p["r"] - 1e-9) & (cA <= cfg.rung_step * p["A0"] * 1.0001) & \
            (cfg.rung_step * p["fmax"] <= lim)
        no_growth = not algo_b.impact_regime(p["fmax"], {"floor": floor}, cfg)
        step = (cr >= p["r"] - 0.05 - 1e-9) & (cA <= p["A0"] * 1.0001) & \
            (no_growth or cfg.jump * p["fmax"] <= ledger.cap)
        ok |= gentler | step
    return ok


def _not_repeat(Z, box, pts, d_min=0.03):
    P = box.norm([p["A0"] for p in pts], [p["r"] for p in pts])
    return np.sqrt(((Z[:, None, :] - P[None, :, :]) ** 2).sum(-1)).min(1) > d_min


def _not_flat(pts):
    rel = np.median([p["obs"].get("relief", 0.0) for p in pts])
    return [p for p in pts if p["obs"].get("relief", 0.0) >= quality.RELIEF_FLOOR * rel]


def procedure(cfg: Config, ledger: safety.ForceLedger, log=print):
    def proc(ctx):
        inst = ctx.inst
        rng = np.random.default_rng(cfg.seed)
        budget = dict(used=0, max=cfg.budget)
        ecfg = algo_b.Config(**{k: getattr(cfg, k) for k in algo_b.Config.__dataclass_fields__})
        ecfg.reserve_lines = cfg.reserve_lines + cfg.bo_lines
        verified, rate = yield from algo_b.explore(ctx, ledger, budget, ecfg, log)
        if verified is None:
            return dict(feasible=False, A0=amplitude_ladder(inst)[0], r=0.95, gain=cfg.g_tune / 2, rate=rate,
                        reason="the gentlest setting breaks the margin even at the slowest rate",
                        lines=budget["used"])
        ladder = amplitude_ladder(inst)
        box = gp.Box(ladder[0], ladder[-1], cfg.r_min, 0.95)
        # every line at the tuning gain and rate is data for the models (violations included)
        pts = [dict(A0=s["A0"], r=s["r"], fmax=s["fmax"], obs=s["obs"])
               for s in ctx.lines if math.isclose(s["gain"], cfg.g_tune) and math.isclose(s["rate"], rate)]
        preds, fallbacks = [], []

        def models():
            relief_ref = relief_of(ctx.lines)
            under = [p for p in pts if p["fmax"] <= ledger.cap]
            fgp = gp.ForceGP(inst, box, cfg.nu, cfg.physics_mean).fit(
                [p["A0"] for p in pts], [p["r"] for p in pts], [p["fmax"] for p in pts])
            qgp = gp.QualityGP(box, cfg.nu, relief_ref if cfg.reserve_feature else None).fit(
                [p["A0"] for p in under], [p["r"] for p in under],
                [max(quality.loss(p["obs"], relief_ref), 1e-12) for p in under])
            return fgp, qgp

        n_bo = min(cfg.bo_lines, budget["max"] - cfg.reserve_lines - budget["used"])
        for _ in range(max(0, n_bo)):
            lim = limit(ledger, budget, cfg)
            ver = [p for p in pts if p["fmax"] <= lim]
            good = _not_flat(ver) or ver
            try:
                fgp, qgp = models()
            except Exception as e:  # noqa: BLE001
                fallbacks.append(f"model fit failed: {e}")
                break
            mq_v, _ = qgp.predict([p["A0"] for p in good], [p["r"] for p in good])
            best = float(np.min(mq_v))
            Z = rng.random((cfg.n_candidates, 2))
            cA, cr = box.denorm(Z)
            cr = np.round(cr, 3)
            mu_f, sd_f = fgp.predict(cA, cr)
            ub = np.exp(mu_f + cfg.beta * sd_f) - gp.F_FLOOR
            ok = (ub <= lim) & _safe_expansion(cA, cr, ver, ledger, cfg, lim, budget.get("floor", 0.0)) & \
                _not_repeat(box.norm(cA, cr), box, pts) & \
                np.array([not ledger.is_banned(a, r_, cfg.g_tune, rate) for a, r_ in zip(cA, cr)])
            if not ok.any():
                fallbacks.append("empty safe set")
                break
            mq, sq = qgp.predict(cA[ok], cr[ok])
            ei = gp.expected_improvement(mq, sq, best)
            j = int(np.argmax(ei))
            A0n, rn = float(cA[ok][j]), float(cr[ok][j])
            pred = dict(A0=A0n, r=rn, mu=float(mu_f[ok][j]), sd=float(sd_f[ok][j]), ub=float(ub[ok][j]),
                        ei=float(ei[j]), q_mu=float(mq[j]), q_sd=float(sq[j]), incumbent=best)
            if A0n < ctx.A0 / 1.25:
                yield from move_amplitude(ctx, ledger, budget, A0n, cfg.g_tune, rate)
            s = yield from measure(ctx, ledger, budget, A0=A0n, r=rn, gain=cfg.g_tune, rate=rate)
            if s is None:
                fallbacks.append("candidate banned")
                break
            pred.update(measured=flog(s["fmax"]), status=s["ledger"],
                        q_measured=math.log(max(quality.loss(s["obs"], relief_of(ctx.lines)), 1e-12)))
            preds.append(pred)
            pts.append(dict(A0=s["A0"], r=s["r"], fmax=s["fmax"], obs=s["obs"]))
            if s["ledger"] == "violation":
                break

        # choice by the quality model's posterior mean over verified, not flattened settings
        lim = limit(ledger, budget, cfg)
        ver = [p for p in pts if p["fmax"] <= lim]
        good = _not_flat(ver) or ver
        try:
            _, qgp = models()
            mq_v, _ = qgp.predict([p["A0"] for p in good], [p["r"] for p in good])
            pick = good[int(np.argmin(mq_v))]
            rule = "posterior mean"
        except Exception as e:  # noqa: BLE001
            fallbacks.append(f"choice model failed: {e}")
            pick, _ = algo_b.choose(verified, ctx, ledger, cfg)
            rule = "B's rule"
        # step back 0.05 in r if anything lower in r at this amplitude failed or was the frontier
        frontier = any(math.isclose(p["A0"], pick["A0"], rel_tol=1e-3) and p["r"] < pick["r"]
                       and p["fmax"] > lim for p in pts) or \
            any(v.get("frontier") and math.isclose(v["A0"], pick["A0"], rel_tol=1e-3)
                and math.isclose(v["r"], pick["r"], abs_tol=1e-3) for v in verified)
        pick = dict(pick, frontier=frontier)
        relief_ref = relief_of(ctx.lines)
        explored = [dict(A0=p["A0"], r=p["r"], fmax=p["fmax"], loss=quality.loss(p["obs"], relief_ref)) for p in pts]
        return (yield from algo_b.finish(ctx, ledger, budget, cfg, pick, rate, dict(
            predictions=preds, fallbacks=fallbacks, explored=explored, choice_rule=rule,
            pick_loss=quality.loss(pick["obs"], relief_ref))))
    return proc
