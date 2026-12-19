"""SUPERSEDED (v1, used only in the smoke test of results/c1x/smoke_v1). Algorithm C: physics-informed constrained Bayesian optimisation for Challenge 1.

Search space: free amplitude A0 (log) and setpoint ratio r, at a fixed tuning gain. The
gain is then set by B's gain stage under the measured ceiling, and the final image is taken
with A's guard, so A, B and C differ only in how they choose (A0, r).

Each iteration (one measured line):
  1. fit a GP to ln(peak force) with a physics prior mean (gp.ForceGP) on every line
     measured at the tuning gain, violations included;
  2. fit a GP to ln(observable loss) (quality.FROZEN) on the lines below the cap;
  3. candidates: random points in a trust region around the best verified setting;
  4. keep those whose force upper bound exp(mu + beta sd) stays below the ledger's margin,
     that are not banned, and whose force uncertainty is below ``max_sigma``;
  5. take the one with the largest expected improvement of the loss.
The trust region grows after an improvement and shrinks after an uncertain or violating
line. If the model cannot be fitted, the safe set is empty or the budget runs out, the
deterministic fallback takes over: a B-style trend step at the incumbent's amplitude, or
stop. A GP bound is not a guarantee; the ledger still records every line.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from afmac.challenges import amplitude_ladder
from afmac.c1x import algo_b_v1 as algo_b, features, gp, quality, safety
from afmac.c1x.algo_b_v1 import F_FLOOR, flog, measure, move_amplitude, gain_stage, verify, relief_of

NM, NN = 1e-9, 1e-9


@dataclass
class Config(algo_b.Config):
    explore_budget: int = 22     # lines before the gain stage (pilot included)
    beta: float = 2.0            # force upper bound: mean + beta sd (in log force)
    nu: float = 2.5              # Matern smoothness (2.5 or 1.5)
    physics_mean: bool = True
    reserve_feature: bool = True # quality GP also sees A0(1-r)/relief
    tr_init: float = 0.25        # trust-region half-width in normalised (ln A0, r) units
    tr_min: float = 0.04
    step_A0: float = 1.45        # safe expansion: at most this factor above a verified A0
    step_r: float = 0.1          # ... and at most this far below its r
    max_sigma: float = 1.0       # do not trust the force model beyond this log-sd
    ei_stop: float = 0.01        # stop exploring when EI < this twice in a row ...
    min_explore: int = 14        # ... but not before this many lines
    n_candidates: int = 400
    A0_max: float = 60 * NM
    seed: int = 0


def procedure(cfg: Config, ledger: safety.ForceLedger, log=print):
    def proc(ctx):
        inst = ctx.inst
        rng = np.random.default_rng(cfg.seed)
        ladder = [a for a in amplitude_ladder(inst) if a <= cfg.A0_max]
        box = gp.Box(ladder[0], ladder[-1], cfg.r_min, 0.95)
        budget = dict(used=0, max=cfg.budget)
        rate = ctx.rate
        pts = []          # every line at the tuning gain: dict(A0, r, fmax, obs)
        preds = []        # force/quality predictions made before each measurement
        log_tr, fallbacks = [], []

        def add(s):
            if s is not None:
                pts.append(dict(A0=s["A0"], r=s["r"], fmax=s["fmax"], obs=s["obs"],
                                status=s["ledger"]))
            return s

        # ---- pilot (as B)
        A0 = ladder[0]
        for _ in range(cfg.rate_halvings + 1):
            s1 = add((yield from measure(ctx, ledger, budget, A0=A0, r=cfg.r_start, gain=cfg.g_tune, rate=rate)))
            s2 = add((yield from measure(ctx, ledger, budget)))
            if s1 and s2 and s1["ledger"] == "safe" and s2["ledger"] == "safe":
                break
            rate /= 2
        else:
            return dict(feasible=False, A0=A0, r=0.95, gain=cfg.g_tune / 2, rate=rate,
                        reason="the gentlest setting breaks the margin even at the slowest rate",
                        lines=budget["used"])

        # ---- initial design: gentle points spread in A0 and r, each vetted by physics
        f_pilot = max(max(s1["fmax"], s2["fmax"]), F_FLOOR)
        fs_pilot = features.force_scale(inst.k, inst.q, A0, cfg.r_start)
        for A0i, ri in ((ladder[min(2, len(ladder) - 1)], 0.9), (ladder[0], 0.7), (ladder[min(4, len(ladder) - 1)], 0.9)):
            f_pred = f_pilot * features.force_scale(inst.k, inst.q, A0i, ri) / fs_pilot
            if f_pred > cfg.rung_headroom * ledger.margin():
                continue
            if A0i < ctx.A0 / 1.25:
                yield from move_amplitude(ctx, ledger, budget, A0i, cfg.g_tune, rate)
            s = add((yield from measure(ctx, ledger, budget, A0=A0i, r=ri, gain=cfg.g_tune, rate=rate)))
            preds.append(dict(kind="physics", A0=A0i, r=ri, mu=math.log(f_pred + F_FLOOR), sd=None,
                              measured=flog(s["fmax"]) if s else None))

        # ---- BO loop
        tr = cfg.tr_init
        small_ei = 0
        while budget["used"] < cfg.explore_budget:
            relief_ref = relief_of(ctx.lines)
            safe_pts = [p for p in pts if p["fmax"] <= ledger.cap]
            ver = [p for p in pts if p["fmax"] <= ledger.margin()]
            if not ver:
                break
            good = _not_flat(ver) or ver
            losses = np.array([quality.loss(p["obs"], relief_ref) for p in safe_pts])
            inc = min(good, key=lambda p: quality.loss(p["obs"], relief_ref))
            best = math.log(max(quality.loss(inc["obs"], relief_ref), 1e-12))
            try:
                fgp = gp.ForceGP(inst, box, cfg.nu, cfg.physics_mean).fit(
                    [p["A0"] for p in pts], [p["r"] for p in pts], [p["fmax"] for p in pts])
                qgp = gp.QualityGP(box, cfg.nu, relief_ref if cfg.reserve_feature else None).fit([p["A0"] for p in safe_pts], [p["r"] for p in safe_pts],
                                                    np.maximum(losses, 1e-12))
            except Exception as e:  # noqa: BLE001
                fallbacks.append(f"model fit failed: {e}")
                step = _fallback_step(ctx, inc, ledger)
                if step is None:
                    break
                add((yield from measure(ctx, ledger, budget, **step)))
                continue
            # noisy observations: the incumbent is the best *posterior mean* among the
            # verified settings (plug-in EI), not the luckiest single line
            mq_v, _ = qgp.predict([p["A0"] for p in good], [p["r"] for p in good])
            inc = good[int(np.argmin(mq_v))]
            best = float(np.min(mq_v))
            z0 = box.norm(inc["A0"], inc["r"])[0]
            Z = np.clip(z0 + rng.uniform(-tr, tr, size=(cfg.n_candidates, 2)), 0, 1)
            cA, cr = box.denorm(Z)
            mu_f, sd_f = fgp.predict(cA, cr)
            ub = np.exp(mu_f + cfg.beta * sd_f) - F_FLOOR
            ok = (ub <= ledger.margin()) & (sd_f <= cfg.max_sigma) & \
                np.array([not ledger.is_banned(a, r_, ctx.gain, rate) for a, r_ in zip(cA, cr)]) & \
                _near_verified(cA, cr, ver, cfg) & _not_repeat(Z, box, pts)
            log_tr.append(dict(tr=tr, n_safe=int(ok.sum()), lines=budget["used"]))
            if not ok.any():
                tr /= 2
                if tr < cfg.tr_min:
                    fallbacks.append("empty safe set")
                    break
                continue
            mq, sq = qgp.predict(cA[ok], cr[ok])
            ei = gp.expected_improvement(mq, sq, best)
            j = int(np.argmax(ei))
            if ei[j] < cfg.ei_stop:
                small_ei += 1
                if small_ei >= 2 and budget["used"] >= cfg.min_explore:
                    break
            else:
                small_ei = 0
            A0n, rn = float(cA[ok][j]), float(np.round(cr[ok][j], 3))
            preds.append(dict(kind="gp", A0=A0n, r=rn, mu=float(mu_f[ok][j]), sd=float(sd_f[ok][j]),
                              ub=float(ub[ok][j]), ei=float(ei[j]), q_mu=float(mq[j]), q_sd=float(sq[j])))
            if A0n < ctx.A0 / 1.25:
                yield from move_amplitude(ctx, ledger, budget, A0n, cfg.g_tune, rate)
            s = add((yield from measure(ctx, ledger, budget, A0=A0n, r=rn, gain=cfg.g_tune, rate=rate)))
            if s is None:
                tr /= 2
                continue
            preds[-1]["measured"] = flog(s["fmax"])
            if s["ledger"] == "uncertain":
                s = add((yield from measure(ctx, ledger, budget)))
            if s is None or s["ledger"] != "safe":
                tr = max(cfg.tr_min, tr / 2)
            elif math.log(max(quality.loss(s["obs"], relief_of(ctx.lines)), 1e-12)) < best - 0.05:
                tr = min(0.5, tr * 1.5)

        # ---- choose the best verified setting, then the shared gain stage and checks
        relief_ref = relief_of(ctx.lines)
        ver = [p for p in pts if p["fmax"] <= ledger.margin()]
        pick = min(_not_flat(ver) or ver, key=lambda p: quality.loss(p["obs"], relief_ref))
        r_use = min(0.95, pick["r"] + (0.025 if pick["fmax"] > 0.7 * ledger.margin() else 0.0))
        yield from move_amplitude(ctx, ledger, budget, pick["A0"], cfg.g_tune, rate)
        ctx.set(A0=pick["A0"], r=r_use, gain=cfg.g_tune, rate=rate)
        yield from verify(ctx, ledger, budget, n=1)
        gain, ginfo = yield from gain_stage(ctx, ledger, budget, cfg, relief_of(ctx.lines))
        verified_ok = yield from verify(ctx, ledger, budget)
        return dict(feasible=True, A0=ctx.A0, r=ctx.r, gain=ctx.gain, rate=rate,
                    reserve=ctx.A0 * (1 - ctx.r), relief=relief_of(ctx.lines), verified_final=verified_ok,
                    lines=budget["used"], predictions=preds, trust_region=log_tr, fallbacks=fallbacks,
                    explored=[dict(A0=p["A0"], r=p["r"], fmax=p["fmax"], status=p["status"],
                                   loss=quality.loss(p["obs"], relief_of(ctx.lines))) for p in pts],
                    pick_loss=quality.loss(pick["obs"], relief_ref), **ginfo)
    return proc


def _near_verified(cA, cr, ver, cfg):
    """Safe expansion (as in SafeOpt): a candidate must lie within one amplitude step above
    and one setpoint step below some setting already measured below the margin. The GP
    bound alone extrapolates too far from a few gentle, zero-force points."""
    ok = np.zeros(len(cA), bool)
    for p in ver:
        ok |= (cA <= cfg.step_A0 * p["A0"] * 1.0001) & (cr >= p["r"] - cfg.step_r - 1e-9)
    return ok


def _not_repeat(Z, box, pts, d_min=0.03):
    """Do not spend a line on (nearly) a setting already measured."""
    P = box.norm([p["A0"] for p in pts], [p["r"] for p in pts])
    d = np.sqrt(((Z[:, None, :] - P[None, :, :]) ** 2).sum(-1)).min(1)
    return d > d_min


def _not_flat(pts):
    """Drop settings whose relief collapsed (quality.RELIEF_FLOOR x the median relief)."""
    rel = np.median([p["obs"].get("relief", 0.0) for p in pts])
    return [p for p in pts if p["obs"].get("relief", 0.0) >= quality.RELIEF_FLOOR * rel]


def _fallback_step(ctx, inc, ledger):
    """Deterministic step when the model is unusable: lower r by 0.05 at the incumbent's
    amplitude if its force is well below the margin, otherwise stop."""
    if inc["fmax"] < 0.3 * ledger.margin() and inc["r"] - 0.05 >= 0.3:
        return dict(A0=inc["A0"], r=inc["r"] - 0.05)
    return None
