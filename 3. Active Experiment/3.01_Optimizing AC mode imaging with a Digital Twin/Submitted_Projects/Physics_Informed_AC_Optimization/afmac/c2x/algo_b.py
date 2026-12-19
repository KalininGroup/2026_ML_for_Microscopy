"""Algorithm B: physics-informed adaptive boundary search for stable repulsive imaging at the
lowest force.

Physics behind each step (evidence: scripts/c2x_offline.py on A's saved runs):

1. Critical amplitude.  The repulsive branch exists only above a critical free amplitude
   A_c: the oscillation must store enough energy (1/2 k A0^2) to push through the attractive
   well.  A_c was 37-67 nm on AC240.  Peak force grows with A0, so the lowest-force operating
   point lies just above A_c.  B climbs a 1.3x amplitude ladder at r = 0.35 (where the
   phase margin is large on every saved sample), then bisects the last bracket twice
   (1.3 -> 1.14 -> 1.07), which A's 1.35x ladder never did.
2. Settling.  The first line after a setting change reads a median 1.15x the next line's
   peak force (62 % of pairs >10 % higher).  Every candidate gets a settling line; it is
   recorded, but candidates are judged on the line after it.
3. Setpoint map.  Margin and force are not monotonic in r on every sample: from 0.5 down to
   0.3 the margin grows and the force grows, below 0.2 some samples gain margin and lose
   force, others lose margin.  B therefore measures r upward from 0.35 in 0.1 steps to
   the edge of the repulsive region, refines that edge once (0.05, then 0.025), and also
   measures r = 0.25 and 0.15.  If no point has a robust margin (m_req + 2 deg), A0 is
   raised 1.12x and the map repeated, at most 3 times.
4. Hysteresis.  The repulsive branch can survive at an r where it could not be entered
   (bistability).  The chosen point is kicked onto the attractive branch for one line
   and must come back unaided: otherwise a single edge event in the final image could
   leave the tip attractive for the rest of the line.
5. Gain.  Line-start transients appeared only at gain 21.4 (3 of 3 runs), and the loop
   broke at 42.8 on two samples.  B uses gain 10, tries 7 (lower peak force), and never
   exceeds 15.  The lower gain is kept only if trace/retrace stays within 1.25x.

Stability of a candidate (on its settled line): every one of the 256 phase readings below
90 deg, phase margin (90 - max phase) >= m_req, and no oscillation signature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from afmac import challenges as ch
from afmac.c2x import features

NM, NN = 1e-9, 1e-9


@dataclass
class Config:
    budget: int = 40           # tuning lines, settling lines included
    g_tune: float = 10.0
    g_low: float = 7.0
    g_max: float = 15.0
    r_probe: float = 0.35
    ladder_factor: float = 1.3
    bisections: int = 2
    m_req: float = 3.0         # deg, settled line
    r_up: float = 0.1
    r_down: tuple = (0.25, 0.15)
    a_second: float = 1.12     # amplitude step when no robust candidate was found yet
    climbs: int = 3            # at most this many such steps
    robust_extra: float = 2.0  # deg above m_req that counts as robust
    reserve: int = 6           # lines kept for the hysteresis and gain checks
    osc_rule: str = "lag1"     # "lag1" = B as benchmarked; "growth" = B2 (see features.oscillating)


def start_amplitude(inst) -> float:
    """The ladder start: 15 nm on AC240, scaled as 1/sqrt(k) (equal stored energy)."""
    a = 15 * NM * math.sqrt(3.43 / inst.k)
    return max(a, ch.amplitude_ladder(inst)[0])


def max_amplitude(inst) -> float:
    return ch.amplitude_ladder(inst, hi=400 * NM)[-1]


def stable(s, cfg) -> bool:
    return (s is not None and s["nonrep"] == 0 and s["margin"] >= cfg.m_req and
            not features.oscillating(s, cfg.osc_rule))


class Budget:
    def __init__(self, n):
        self.n, self.used = n, 0

    def left(self):
        return self.n - self.used


def measure(ctx, budget, settle=True, **kw):
    """Move (if asked) and measure; returns the settled line (or the only line)."""
    s = yield ctx.set(**kw)
    budget.used += 1
    if settle and s["changed"] and budget.left() > 0:
        s = yield ctx.set()
        budget.used += 1
    return s


def move(ctx, budget, A0, r, gain):
    """Lowering A0 sharply while r stays low pushes the tip into the surface: scan one
    near-free line first (as A's ``goto`` does)."""
    if A0 < 0.85 * ctx.A0:
        yield ctx.set(A0=A0, r=0.95, gain=gain)
        budget.used += 1
    return (yield from measure(ctx, budget, A0=A0, r=r, gain=gain))


def _cand(s, tag):
    return dict(A0=s["A0"], r=s["r"], gain=s["gain"], fmax=s["fmax"], f99=s["f99"], fmed=s["fmed"],
                margin=s["margin"], margin_p99=s["margin_p99"], nonrep=s["nonrep"], tr_rt=s.get("tr_rt"),
                lag1=s.get("lag1"), amp_err=s.get("amp_err"), index=s["index"], tag=tag)


def critical_amplitude(ctx, budget, cfg, log=print):
    """Ladder up at r_probe, then bisect. Returns (A_hit, A_miss, info) or (None, A_last, info)."""
    inst = ctx.inst
    A, A_max = start_amplitude(inst), max_amplitude(inst)
    miss, hit = None, None
    yield ctx.set(A0=A, r=0.9, gain=cfg.g_tune)                       # engage gently
    budget.used += 1
    while A <= A_max and budget.left() > cfg.reserve + 8:
        s = yield ctx.set(A0=A, r=cfg.r_probe, gain=cfg.g_tune)
        budget.used += 1
        if s["rep_frac"] >= 0.9:
            s2 = yield ctx.set()
            budget.used += 1
            if s2["nonrep"] == 0:
                hit = A
                break
        miss = A
        A *= cfg.ladder_factor
    if hit is None:
        return None, miss, dict(reason="no repulsive line up to the largest amplitude tried")
    for _ in range(cfg.bisections if miss is not None else 0):
        if budget.left() <= cfg.reserve + 10:
            break
        mid = math.sqrt(miss * hit)
        s = yield from move(ctx, budget, mid, cfg.r_probe, cfg.g_tune)
        if stable(s, cfg):
            hit = mid
        else:
            miss = mid
    log(f"  B: critical amplitude between {0 if miss is None else miss/NM:.1f} and {hit/NM:.1f} nm")
    return hit, miss, {}


def setpoint_map(ctx, budget, cfg, A0, down=True, log=print):
    """Candidates at A0: r_probe, then up in 0.1 steps to the edge (refined 0.05 then 0.025),
    then the low-r points.  Returns the list of measured candidates (stable or not)."""
    out = []
    s = yield from move(ctx, budget, A0, cfg.r_probe, cfg.g_tune)
    out.append(_cand(s, "probe"))
    probe_ok = stable(s, cfg)
    r_ok, r_bad = cfg.r_probe, (None if probe_ok else cfg.r_probe)
    r = cfg.r_probe + cfg.r_up
    while probe_ok and r <= 0.9 + 1e-9 and budget.left() > cfg.reserve + 2:
        s = yield from measure(ctx, budget, r=r)
        out.append(_cand(s, "up"))
        if stable(s, cfg):
            r_ok = r
            r += cfg.r_up
        else:
            r_bad = r
            break
    for step in (0.05, 0.025):                                      # refine the edge
        if not probe_ok or r_bad is None or r_bad - r_ok <= step + 1e-9 or budget.left() <= cfg.reserve + 2:
            continue
        r = r_ok + step
        s = yield from measure(ctx, budget, r=r)
        out.append(_cand(s, "edge"))
        if stable(s, cfg):
            r_ok = r
        else:
            r_bad = r
    if down or not probe_ok:
        for r in cfg.r_down:
            if budget.left() <= cfg.reserve + 2:
                break
            s = yield from measure(ctx, budget, r=r)
            out.append(_cand(s, "low-r"))
    return out


def hysteresis_ok(ctx, budget, cfg, c, r_kick):
    """Kick onto the attractive side for one line, come back; True if it recovers."""
    yield ctx.set(A0=c["A0"], r=r_kick, gain=c["gain"])
    budget.used += 1
    s = yield from measure(ctx, budget, A0=c["A0"], r=c["r"], gain=c["gain"])
    return stable(s, cfg), _cand(s, "after-kick")


def gain_check(ctx, budget, cfg, c):
    """Try the lower gain; keep it if the settled force is lower and tracking holds."""
    s = yield from measure(ctx, budget, A0=c["A0"], r=c["r"], gain=cfg.g_low)
    t = _cand(s, "gain")
    ok = stable(s, cfg) and t["fmax"] < c["fmax"] and \
        (c["tr_rt"] is None or t["tr_rt"] is None or t["tr_rt"] <= 1.25 * c["tr_rt"])
    return (t if ok else None), t


def select(cands, cfg):
    st = [c for c in cands if c["nonrep"] == 0 and c["margin"] >= cfg.m_req and
          not features.oscillating(c, cfg.osc_rule)]
    return sorted(st, key=lambda c: (c["fmax"], -c["margin"]))


def finish(ctx, budget, cfg, cands, info, log=print):
    """Hysteresis check down the force-ranked list, then the gain check."""
    ranked = select(cands, cfg)
    if not ranked:
        return dict(feasible=False, reason="no stable repulsive candidate", candidates=cands, **info)
    unstable = [c for c in cands if c not in ranked]
    edge = min([c["r"] for c in unstable if c["r"] > ranked[0]["r"] and abs(c["A0"] - ranked[0]["A0"]) < 1e-12],
               default=None)
    chosen, checks = None, []
    for c in ranked[:3]:
        if budget.left() < 3:
            break
        r_kick = min(0.95, (edge if edge is not None else c["r"]) + 0.15)
        ok, after = yield from hysteresis_ok(ctx, budget, cfg, c, r_kick)
        checks.append(dict(candidate=c, r_kick=r_kick, recovered=ok, after=after))
        if ok:
            chosen = dict(c)
            chosen["fmax"] = max(c["fmax"], after["fmax"])
            break
    if chosen is None:
        chosen = dict(ranked[0])
        chosen["hysteresis"] = "not verified"
    gain_info = None
    if budget.left() >= 2 and cfg.g_low < chosen["gain"]:
        better, tried = yield from gain_check(ctx, budget, cfg, chosen)
        gain_info = tried
        if better is not None:
            chosen.update(gain=better["gain"], fmax=better["fmax"], tr_rt=better["tr_rt"])
    same_A = [c for c in ranked if abs(c["A0"] - chosen["A0"]) < 1e-12]
    r_safe = max(same_A, key=lambda c: c["margin"])["r"] if same_A else chosen["r"]
    return dict(feasible=True, A0=chosen["A0"], r=chosen["r"], gain=min(chosen["gain"], cfg.g_max),
                rate=ctx.rate, fmax_tuning=chosen["fmax"], margin_tuning=chosen["margin"], r_safe=r_safe,
                candidates=cands, ranked=[(c["A0"], c["r"], c["fmax"]) for c in ranked],
                hysteresis_checks=checks, gain_check=gain_info, lines=budget.used, **info)


def procedure(cfg: Config, log=print):
    def proc(ctx):
        budget = Budget(cfg.budget)
        hit, miss, info = yield from critical_amplitude(ctx, budget, cfg, log)
        if hit is None:
            return dict(feasible=False, A0=miss, r=cfg.r_probe, gain=cfg.g_tune, rate=ctx.rate,
                        lines=budget.used, **info)
        info = dict(A_c_hit=hit, A_c_miss=miss)
        cands, A = [], hit
        for k in range(cfg.climbs + 1):
            cands += yield from setpoint_map(ctx, budget, cfg, A, down=(k == 0), log=log)
            robust = [c for c in select(cands, cfg) if c["margin"] >= cfg.m_req + cfg.robust_extra]
            if robust or budget.left() <= cfg.reserve + 4:
                break
            A *= cfg.a_second                    # no robust point yet: a little more amplitude
        res = yield from finish(ctx, budget, cfg, cands, info, log)
        if not res["feasible"]:
            res.update(A0=hit, r=cfg.r_probe, gain=cfg.g_tune, rate=ctx.rate, lines=budget.used)
        return res
    return proc


def fallback_choice(cands, cfg):
    """The most repulsive measured point (largest margin), for when nothing is stable."""
    if not cands:
        return None
    return max(cands, key=lambda c: (c["nonrep"] == 0, c["margin"]))


__all__ = ["Config", "procedure", "stable", "select", "start_amplitude", "fallback_choice", "np"]
