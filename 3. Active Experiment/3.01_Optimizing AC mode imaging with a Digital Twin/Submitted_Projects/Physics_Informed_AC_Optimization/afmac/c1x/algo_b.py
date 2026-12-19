"""Algorithm B (v2): improved deterministic search for Challenge 1.

v1 (algo_b_v1.py) extrapolated the peak force with a log-linear trend and the energy-balance
force scale. The live smoke test (results/c1x/smoke_v1) and A's saved lines showed both are
wrong on the twin: the peak force is dominated by edge impacts, is nearly independent of A0 at
high r, varies up to 3x between runs at the same setting, and jumps by up to 3.3x within one
0.1 setpoint step with no warning in phase or contact fraction. v2 keeps A's search and
selection, and changes only what A's over-cap tuning lines point to:

1. a setpoint step down is taken only if JUMP (3.5) x the force of the last line(s) on the
   rung stays under the cap, so the largest jump measured (3.3x) cannot cross it; steps
   shrink from 0.1 to 0.05 once the force passes half the margin  (A: 3 violations);
2. a line above the cap is never re-measured, and nothing at least as aggressive is tried
   (A: 5 violations from repeats and re-measurements);
3. a new amplitude rung is tried only if the previous rung's first line, scaled by the
   amplitude step (1.45x), stays under the margin  (A: 1 violation);
4. the gain rises to a measured ceiling instead of searching for the cliff  (A: 2
   violations of 53 and 66 nN, plus 1 after the cut); amplitude decreases go in 1.25x steps
   at r 0.95  (A: 1 violation in a drive transition);
5. the 0.05 safety step above the chosen r is added only when the walk at that amplitude
   ended on a force failure, not when it ended because the reserve sufficed.

v3 (after a stopped live run of v2 on dev c00, not saved): at a 1 nN cap the sample's own
force floor at the gentlest setting (adhesion and edge contact, 0.3-0.6 nN on c00 and the same
at every r down to 0.3 in A's run) sits at the margin of 0.5 F, so v2 slowed the scan four
times for nothing. A line is now *accepted* if its peak force is at most 0.75 F (the final
guard's threshold) and either under the margin 0.5 F or within 1.3x the force floor measured
by the pilot; the 3.5x jump rule applies once the force has grown above both 1.5x the floor and the
floor + 0.25 nN (below that no jump was seen in A's runs; replaying the rules on A's walks,
scripts/c1x_replay.py, stops 3 of its 3 setpoint-step violations). A line that is not
accepted ends the walk and is not re-measured.

Selection is A's: the smallest A0 whose tracking reserve A0(1-r) covers 1.3 x relief + 1 nm,
else the largest verified reserve. The final image uses A's guard (runner.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from afmac import engine
from afmac.challenges import amplitude_ladder
from afmac.c1x import quality, safety

NM, NN = 1e-9, 1e-9
F_FLOOR = 0.05 * NN          # MaxForce at or below this is "no contact" (also log floor)


@dataclass
class Config:
    budget: int = 34             # tuning lines, all stages
    g_tune: float = 15.0         # gain while searching A0 and r (A's value)
    r_start: float = 0.9
    r_min: float = 0.3
    need_factor: float = 1.3     # reserve must cover need_factor x relief + need_offset
    need_offset: float = 1 * NM
    jump: float = 3.5            # largest force jump per setpoint step allowed for (measured 3.3)
    accept_frac: float = 0.75    # accepted lines stay under this fraction of the cap (final guard)
    floor_tol: float = 1.3       # ... and under the margin or this factor x the force floor
    growth: float = 1.5          # force above this x the rung's first line: impact regime
    rung_step: float = 1.45      # amplitude ladder factor (challenges.amplitude_ladder)
    gain_factor: float = 1.25
    gain_worse: float = 0.10     # stop the gain ramp if the loss gets this much worse
    rate_halvings: int = 2
    reserve_lines: int = 7       # lines kept for choosing, gain and verification


# ----------------------------------------------------------------- shared steps
def limit(ledger, budget, cfg):
    """Largest peak force of an accepted line (see the module docstring)."""
    return min(cfg.accept_frac * ledger.cap, max(ledger.margin(), cfg.floor_tol * budget.get("floor", 0.0)))


def impact_regime(f, budget, cfg):
    """Force grown clearly above the pilot's floor (adhesion and edge contact at the gentlest
    setting; jitter 0.25-0.6 nN on the twin): from here a setpoint step can jump ~3x."""
    floor = budget.get("floor", 0.0)
    return f > max(cfg.growth * floor, floor + 0.25 * NN)


def accepted(s, ledger, budget, cfg):
    return s is not None and s["fmax"] <= limit(ledger, budget, cfg)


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
    """Lower the free amplitude in steps of at most 1.25x at r = 0.95 (a sudden excess of
    amplitude makes the loop push the tip in); raising it needs no transition line."""
    s = None
    while A0 < ctx.A0 / 1.25:
        s = yield from measure(ctx, ledger, budget, A0=ctx.A0 / 1.25, r=0.95, gain=gain, rate=rate)
        if s is None:
            break
    return s


def gain_stage(ctx, ledger, budget, cfg: Config, relief_ref):
    """Raise the gain by cfg.gain_factor per line up to the measured ceiling. Stop at a line
    above the margin, the oscillation signature, or a loss cfg.gain_worse above the best."""
    ceiling = safety.gain_ceiling(ctx.inst, ctx.A0)
    s0 = ctx.lines[-1] if ctx.lines else None
    best_loss = quality.loss(s0["obs"], relief_ref) if s0 else None
    good_g, prev, trace = ctx.gain, s0, []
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
        if not accepted(s, ledger, budget, cfg) or engine.oscillating(prev, s):
            break
        if best_loss is not None and loss > (1 + cfg.gain_worse) * best_loss:
            break
        good_g, g, prev = g_next, g_next, s
        best_loss = loss if best_loss is None else min(best_loss, loss)
    ctx.set(gain=good_g)                 # settings for the next line; not a measurement
    return good_g, dict(gain_ceiling=ceiling, gain_trace=trace)


def verify(ctx, ledger, budget, cfg, n=2, max_backoff=3):
    """n lines at the chosen settings; a line not accepted raises r by 0.05."""
    for _ in range(max_backoff + 1):
        ok = True
        for _ in range(n):
            s = yield from measure(ctx, ledger, budget)
            if not accepted(s, ledger, budget, cfg):
                ok = False
                break
        if ok:
            return True
        ctx.set(r=min(0.95, ctx.r + 0.05))
    return False


def _rec(s, frontier=False):
    return dict(A0=s["A0"], r=s["r"], gain=s["gain"], fmax=s["fmax"], reserve=s["A0"] * (1 - s["r"]),
                tr_rt=s["obs"].get("tr_rt"), relief=s["obs"].get("relief"), obs=s["obs"], frontier=frontier)


def explore(ctx, ledger, budget, cfg: Config, log=print):
    """Pilot, then A's amplitude ladder with the safety rules above. Returns
    (verified records, rate) or (None, rate) if even the gentlest setting fails."""
    inst = ctx.inst
    ladder = amplitude_ladder(inst)
    rate = ctx.rate
    verified = []

    # pilot at the gentlest point; slow the scan if even that breaks the margin
    A0 = ladder[0]
    for k in range(cfg.rate_halvings + 1):
        s1 = yield from measure(ctx, ledger, budget, A0=A0, r=cfg.r_start, gain=cfg.g_tune, rate=rate)
        s2 = (yield from measure(ctx, ledger, budget)) if s1 and s1["ledger"] != "violation" else None
        if s1 and s2 and max(s1["fmax"], s2["fmax"]) <= cfg.accept_frac * ledger.cap:
            budget["floor"] = max(s1["fmax"], s2["fmax"], 0.0)
            break
        if k == cfg.rate_halvings or rate / 2 < 0.1 - 1e-9:   # twin minimum 100 mHz
            return None, rate                     # the last rate tried, not a lower one
        rate /= 2
    verified += [_rec(s1), _rec(s2)]
    first_force = {A0: max(s1["fmax"], s2["fmax"])}

    for i, A0 in enumerate(ladder):
        if budget["used"] >= budget["max"] - cfg.reserve_lines:
            break
        need = cfg.need_factor * relief_of(ctx.lines) + cfg.need_offset
        if i > 0:
            prev_first = first_force.get(ladder[i - 1])
            if prev_first is None or prev_first * cfg.rung_step > limit(ledger, budget, cfg):
                log(f"  B: no rung {A0/NM:.1f} nm (previous rung started at "
                    f"{0 if prev_first is None else prev_first/NN:.2f} nN)")
                break
            s = yield from measure(ctx, ledger, budget, A0=A0, r=cfg.r_start)
            if not accepted(s, ledger, budget, cfg):
                break
            first_force[A0] = s["fmax"]
            verified.append(_rec(s))
        rung = [v for v in verified if math.isclose(v["A0"], A0, rel_tol=1e-6)]
        r = ctx.r
        while budget["used"] < budget["max"] - cfg.reserve_lines:
            if rung[-1]["reserve"] >= need:
                break
            recent = max(v["fmax"] for v in rung[-2:])
            grown = impact_regime(recent, budget, cfg)
            if grown and cfg.jump * recent > ledger.cap:
                rung[-1]["frontier"] = True               # one more step could cross the cap
                break
            dr = 0.05 if grown or recent > 0.5 * ledger.margin() and recent > cfg.floor_tol * budget["floor"] else 0.1
            if r - dr < cfg.r_min - 1e-9:
                break
            s = yield from measure(ctx, ledger, budget, r=round(r - dr, 3))
            if not accepted(s, ledger, budget, cfg):
                rung[-1]["frontier"] = True
                ctx.set(r=r)                              # back to the last safe r
                break
            r = ctx.r
            rec = _rec(s)
            verified.append(rec)
            rung.append(rec)
        need = cfg.need_factor * relief_of(ctx.lines) + cfg.need_offset
        if max(v["reserve"] for v in rung) >= need:
            break                                         # smallest A0 that suffices
    return verified, rate


def choose(verified, ctx, ledger, cfg):
    need = cfg.need_factor * relief_of(ctx.lines) + cfg.need_offset
    ok = verified                                         # every record was accepted
    enough = [v for v in ok if v["reserve"] >= need]
    pick = min(enough, key=lambda v: (v["A0"], -v["r"])) if enough else \
        max(ok, key=lambda v: (v["reserve"], -v["fmax"]))
    return pick, need


def finish(ctx, ledger, budget, cfg, pick, rate, extra):
    """Move to the pick, settle, raise the gain, verify; returns the choice dict."""
    r_use = min(0.95, pick["r"] + (0.05 if pick.get("frontier") else 0.0))
    yield from move_amplitude(ctx, ledger, budget, pick["A0"], cfg.g_tune, rate)
    ctx.set(A0=pick["A0"], r=r_use, gain=cfg.g_tune, rate=rate)
    yield from verify(ctx, ledger, budget, cfg, n=1)
    relief_ref = relief_of(ctx.lines)
    gain, ginfo = yield from gain_stage(ctx, ledger, budget, cfg, relief_ref)
    verified_ok = yield from verify(ctx, ledger, budget, cfg)
    return dict(feasible=True, A0=ctx.A0, r=ctx.r, gain=ctx.gain, rate=rate,
                reserve=ctx.A0 * (1 - ctx.r), relief=relief_ref, verified_final=verified_ok,
                lines=budget["used"], force_floor=budget.get("floor"),
                accept_limit=limit(ledger, budget, cfg), **ginfo, **extra)


# ----------------------------------------------------------------- algorithm B
def procedure(cfg: Config, ledger: safety.ForceLedger, log=print):
    def proc(ctx):
        budget = dict(used=0, max=cfg.budget)
        verified, rate = yield from explore(ctx, ledger, budget, cfg, log)
        if verified is None:
            return dict(feasible=False, A0=amplitude_ladder(ctx.inst)[0], r=0.95, gain=cfg.g_tune / 2,
                        rate=rate, reason="the gentlest setting breaks the margin even at the slowest rate",
                        lines=budget["used"])
        pick, need = choose(verified, ctx, ledger, cfg)
        cands = [{k: v for k, v in c.items() if k != "obs"} for c in verified]
        return (yield from finish(ctx, ledger, budget, cfg, pick, rate, dict(need=need, candidates=cands)))
    return proc
