"""SUPERSEDED (v1, used only in the smoke test of results/c1x/smoke_v1). Algorithm B: improved deterministic search for Challenge 1.

What changed against algorithm A, each traced to an over-cap tuning line of A
(results/c1x/offline/violations.csv):

1. setpoint walk with adaptive steps (0.1 -> 0.05 -> 0.025 as the force approaches the
   margin) and a log-linear force trend: a step is only taken if 1.5x its predicted peak
   force stays under the margin  (A: fixed 0.1 steps; 01 and 05 jumped 2-3x per step);
2. a new amplitude rung starts only if the force scale k A0 sqrt(1-r^2)/Q, carried over from
   the last verified line, predicts at most half the margin  (A: always restarted at r 0.9;
   05 went to 14 nN);
3. the integral gain never exceeds a measured, amplitude-dependent ceiling (safety.py)
   (A: crossed the cliff to find it; 03 and 07 hit 53 and 66 nN with no warning);
4. a setting that broke the cap is never measured again, and nothing more aggressive is
   tried  (A: re-measured over-cap settings);
5. amplitude decreases go down in steps of at most 1.25x at r = 0.95  (A: one jump);
6. early stopping: the first rung whose reserve covers the relief ends the search, the gain
   stage stops when the observable loss improves by < 3 %, and a hard budget caps tuning.

The selection rule itself is A's: the smallest A0 whose tracking reserve covers 1.3x the
observed relief + 1 nm, else the largest verified reserve. The final image is taken with A's
guard, unchanged, so the comparison isolates tuning.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from afmac import engine
from afmac.challenges import amplitude_ladder
from afmac.c1x import features, quality, safety

NM, NN = 1e-9, 1e-9
F_FLOOR = 0.05 * NN          # MaxForce at or below this is "no contact" (also log floor)


@dataclass
class Config:
    budget: int = 32             # tuning lines, all stages
    g_tune: float = 12.0         # gain while searching A0 and r
    r_start: float = 0.9
    r_min: float = 0.3
    need_factor: float = 1.3     # reserve must cover need_factor x relief + need_offset
    need_offset: float = 1 * NM
    trend_safety: float = 1.5
    rung_headroom: float = 0.5   # untested extrapolation to a new rung: <= this x margin
    gain_factor: float = 1.25
    gain_min_gain: float = 0.03  # stop the gain ramp when the loss improves by less
    rate_halvings: int = 2


# ----------------------------------------------------------------- shared steps
def flog(f):
    return math.log(max(f, 0.0) + F_FLOOR)


def relief_of(lines):
    return max((s["obs"].get("relief", 0.0) for s in lines), default=0.0)


def measure(ctx, ledger, budget, **settings):
    """One line at the given settings unless banned; returns stats or None if banned."""
    A0 = settings.get("A0", ctx.A0)
    r = settings.get("r", ctx.r)
    gain = settings.get("gain", ctx.gain)
    rate = settings.get("rate", ctx.rate)
    if ledger.is_banned(A0, r, gain, rate):
        return None
    s = yield ctx.set(**settings)
    budget["used"] += 1
    return s


def move_amplitude(ctx, ledger, budget, A0, gain, rate):
    """Change the free amplitude safely: decreases in steps of at most 1.25x at r = 0.95,
    so the loop never sees a sudden excess of amplitude; returns the last stats."""
    s = None
    while A0 < ctx.A0 / 1.25:
        s = yield from measure(ctx, ledger, budget, A0=ctx.A0 / 1.25, r=0.95, gain=gain, rate=rate)
    if A0 < 0.97 * ctx.A0:
        s = yield from measure(ctx, ledger, budget, A0=A0, r=0.95, gain=gain, rate=rate)
    return s


def gain_stage(ctx, ledger, budget, cfg: Config, relief_ref):
    """Raise the gain by cfg.gain_factor per line up to the measured ceiling; stop at the
    first sign of trouble (force above margin, oscillation signature, loss not improving)."""
    ceiling = safety.gain_ceiling(ctx.inst, ctx.A0)
    good_g, prev, prev_loss = ctx.gain, None, None
    trace = []
    g = ctx.gain
    while budget["used"] < budget["max"] - 2:
        g_next = min(g * cfg.gain_factor, ceiling)
        if g_next <= g * 1.01:
            break
        s = yield from measure(ctx, ledger, budget, gain=g_next)
        if s is None:
            break
        loss = quality.loss(s["obs"], relief_ref)
        trace.append(dict(gain=g_next, fmax=s["fmax"], loss=loss, status=s["ledger"]))
        if s["ledger"] != "safe" or engine.oscillating(prev, s):
            break
        good_g, g = g_next, g_next
        if prev_loss is not None and loss > (1 - cfg.gain_min_gain) * prev_loss:
            break
        prev, prev_loss = s, loss
    if ctx.gain != good_g:
        ctx.set(gain=good_g)            # settings for the next line; not a measurement
    return good_g, dict(gain_ceiling=ceiling, gain_trace=trace)


def verify(ctx, ledger, budget, n=2, max_backoff=3):
    """Two lines at the chosen settings; any line over the margin raises r by 0.05."""
    for _ in range(max_backoff + 1):
        ok = True
        for _ in range(n):
            s = yield from measure(ctx, ledger, budget)
            if s is None or s["ledger"] != "safe":
                ok = False
                break
        if ok:
            return True
        ctx.set(r=min(0.95, ctx.r + 0.05))
    return False


# ----------------------------------------------------------------- algorithm B
def procedure(cfg: Config, ledger: safety.ForceLedger, log=print):
    def proc(ctx):
        inst = ctx.inst
        ladder = amplitude_ladder(inst)
        budget = dict(used=0, max=cfg.budget)
        rate = ctx.rate
        verified = []                 # safe single lines: dict(A0, r, fmax, reserve, loss)

        # ---- pilot at the gentlest point; slow down if even that breaks the margin
        A0 = ladder[0]
        for _ in range(cfg.rate_halvings + 1):
            s1 = yield from measure(ctx, ledger, budget, A0=A0, r=cfg.r_start, gain=cfg.g_tune, rate=rate)
            s2 = yield from measure(ctx, ledger, budget)
            if s1 and s2 and s1["ledger"] == "safe" and s2["ledger"] == "safe":
                break
            rate /= 2
        else:
            return dict(feasible=False, A0=A0, r=0.95, gain=cfg.g_tune / 2, rate=rate,
                        reason="the gentlest setting breaks the margin even at the slowest rate",
                        lines=budget["used"])
        for s in (s1, s2):
            verified.append(_rec(s))
        relief = relief_of(ctx.lines)

        # ---- amplitude rungs, setpoint walk on each
        last_rung_reserve = -1.0
        for i, A0 in enumerate(ladder):
            need = cfg.need_factor * relief_of(ctx.lines) + cfg.need_offset
            if i > 0:
                # carry the force over from the last verified line by the physics scale
                ref = verified[-1]
                f_pred = max(ref["fmax"], F_FLOOR) * \
                    features.force_scale(inst.k, inst.q, A0, cfg.r_start) / \
                    max(features.force_scale(inst.k, inst.q, ref["A0"], ref["r"]), 1e-30)
                if f_pred > cfg.rung_headroom * ledger.margin():
                    log(f"  B: stop at rung {A0/NM:.1f} nm, predicted {f_pred/NN:.2f} nN")
                    break
                # start the new rung at the lowest r (0.05 grid, not below the last rung's
                # start) where the same physics scaling predicts <= rung_headroom x margin:
                # walking down from 0.9 again on every rung spent most of A's lines
                r0 = cfg.r_start
                for rr in np.arange(cfg.r_start, max(ref["r"], cfg.r_min) - 1e-9, -0.05):
                    fp = max(ref["fmax"], F_FLOOR) * features.force_scale(inst.k, inst.q, A0, rr) / \
                        max(features.force_scale(inst.k, inst.q, ref["A0"], ref["r"]), 1e-30)
                    if fp > cfg.rung_headroom * ledger.margin():
                        break
                    r0 = float(round(rr, 3))
                s = yield from measure(ctx, ledger, budget, A0=A0, r=r0)
                if s is None or s["ledger"] == "violation":
                    break
                if s["ledger"] == "uncertain":
                    s = yield from measure(ctx, ledger, budget)
                    if s is None or s["ledger"] != "safe":
                        break
                verified.append(_rec(s))
            rung = [v for v in verified if math.isclose(v["A0"], A0, rel_tol=1e-6)]
            r = ctx.r
            dr = 0.1
            while budget["used"] < budget["max"] - 6:
                if rung and rung[-1]["reserve"] >= need:
                    break
                f_now = rung[-1]["fmax"] if rung else F_FLOOR
                frac = max(f_now, 0) / ledger.margin()
                dr = 0.1 if frac < 0.3 else 0.05 if frac < 0.6 else 0.025
                slope = 0.0
                if len(rung) >= 2:
                    a, b = rung[-2], rung[-1]
                    if a["r"] > b["r"]:
                        slope = max(0.0, (flog(b["fmax"]) - flog(a["fmax"])) / (a["r"] - b["r"]))
                while dr >= 0.025 - 1e-9:
                    f_pred = math.exp(flog(f_now) + slope * dr) - F_FLOOR
                    if cfg.trend_safety * f_pred <= ledger.margin():
                        break
                    dr /= 2
                if dr < 0.025 - 1e-9 or r - dr < cfg.r_min - 1e-9:
                    break                                     # force frontier or r floor
                s = yield from measure(ctx, ledger, budget, r=r - dr)
                if s is None:
                    break
                if s["ledger"] == "uncertain":
                    s = yield from measure(ctx, ledger, budget)
                    if s is None:
                        break
                if s["ledger"] != "safe":
                    break                                     # back to the last safe r
                r = ctx.r
                rec = _rec(s)
                verified.append(rec)
                rung.append(rec)
            best_here = max((v["reserve"] for v in rung), default=0.0)
            if best_here >= need:
                break                                         # smallest A0 that suffices
            if best_here <= last_rung_reserve + 0.2 * NM or budget["used"] >= budget["max"] - 6:
                break                                         # larger A0 no longer helps
            last_rung_reserve = best_here

        # ---- choose (A's rule), move there, gain, verify
        need = cfg.need_factor * relief_of(ctx.lines) + cfg.need_offset
        ok = [v for v in verified if v["fmax"] <= ledger.margin()]
        enough = [v for v in ok if v["reserve"] >= need]
        pick = min(enough, key=lambda v: (v["A0"], -v["r"])) if enough else \
            max(ok, key=lambda v: (v["reserve"], -v["fmax"]))
        r_use = min(0.95, pick["r"] + (0.025 if pick["fmax"] > 0.7 * ledger.margin() else 0.0))
        yield from move_amplitude(ctx, ledger, budget, pick["A0"], cfg.g_tune, rate)
        ctx.set(A0=pick["A0"], r=r_use, gain=cfg.g_tune, rate=rate)
        yield from verify(ctx, ledger, budget, n=1)          # settle at the pick
        relief_ref = relief_of(ctx.lines)
        gain, ginfo = yield from gain_stage(ctx, ledger, budget, cfg, relief_ref)
        verified_ok = yield from verify(ctx, ledger, budget)
        return dict(feasible=True, A0=ctx.A0, r=ctx.r, gain=ctx.gain, rate=rate,
                    reserve=ctx.A0 * (1 - ctx.r), relief=relief_ref, need=need,
                    verified_final=verified_ok, lines=budget["used"], candidates=verified, **ginfo)
    return proc


def _rec(s):
    return dict(A0=s["A0"], r=s["r"], gain=s["gain"], fmax=s["fmax"], reserve=s["A0"] * (1 - s["r"]),
                tr_rt=s["obs"].get("tr_rt"), relief=s["obs"].get("relief"))
