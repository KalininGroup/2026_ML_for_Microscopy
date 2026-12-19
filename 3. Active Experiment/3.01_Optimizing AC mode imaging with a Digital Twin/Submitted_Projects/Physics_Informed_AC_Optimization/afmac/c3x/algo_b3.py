"""Challenge 3, algorithm B3: B with the two weaknesses found in its benchmark fixed.
B (algo_b.py) is kept unchanged as benchmarked; B3 is selected with ``--algo B3``.

Findings (results/c3x, val and blind) and the changes they motivate:

1. AC160 (k 26 N/m): B scaled the amplitude UP with sqrt(k/3.43) (25 nm start) and found
   every point at f99 6-14 nN with contact on every reading. A's ladder on val v03 showed
   the force falling monotonically with A0 down to its smallest rung (f99 2.2 nN at 3 nm).
   B3 scales amplitudes with sqrt(3.43/k) (equal oscillation energy 1/2 k A0^2; no change on
   AC240): AC160 starts at 3.3 nm, cap 10 nm; after a force failure it tries up to 4 rungs
   down (B: 2), never below 2 nm.
2. Stiff/soft (val v02, v06): B's final frames had 3-11 single readings of 17-26 nN.
   * v06: B settled at 19.2 nm r 0.7, whose neighbours both failed on force (27.9 nm: 47 nN;
     r 0.5: 30 nN): a point on the boundary, which other parts of the frame cross.
     B3 steps back one amplitude rung when the rung above AND a lower r at the chosen
     amplitude both failed on force.
   * v02: gain 24 gave a 21 nN line, B re-measured, saw 1.4 nN and kept gain 24.  In the
     gain stage B3 treats a force spike as a failure (no re-measure): a spike after a gain
     step means the loop is near its limit.
   * B3 never climbs back to an amplitude that already failed on force.
3. When no point meets the absolute thresholds (f99 2 nN, peak 6 nN), B imaged at 1 Hz.
   B3 continues the gain and rate search with limits relative to the gentlest attractive
   line measured (f99 <= 1.25 x, peak <= 1.5 x its values, never below the absolute ones),
   reports ``feasible: False, force_limits: "relative"``, and passes the limits to the
   supervisor.  The rate is then still the fastest one that does not raise the force.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from afmac.c3x import algo_b
from afmac.c3x.algo_b import Budget, clean, force_ok, why

NM = 1e-9


@dataclass
class Config(algo_b.Config):
    down_rungs: int = 4
    a_min: float = 2 * NM            # never below (tracking reserve and setpoint resolution)
    rel_f99: float = 1.25
    rel_fmax: float = 1.5
    budget: int = 26


def scale(inst):
    return math.sqrt(3.43 / inst.k)


def measure(ctx, budget, cfg, recheck=True, ref=None, **kw):
    if recheck:
        s = yield from algo_b.measure(ctx, budget, cfg, ref=ref, **kw)
        return s
    s = yield ctx.set(**kw)
    budget.used += 1
    return s


def window(ctx, budget, cfg, log=print):
    sc = scale(ctx.inst)
    a0, cap = cfg.a_start * sc, cfg.a_cap * sc
    down = [a for a in (a0 / cfg.a_factor ** i for i in range(1, cfg.down_rungs + 1)) if a >= cfg.a_min]
    yield ctx.set(A0=a0, r=cfg.r_engage, gain=cfg.gains[0])
    budget.used += 1
    s = yield from measure(ctx, budget, cfg, A0=a0, r=cfg.r_window)
    tried, force_fail_A0 = [s], math.inf
    if not clean(s, cfg):
        forced = not force_ok(s, cfg)
        if forced:
            force_fail_A0 = a0
        plan = ([dict(r=cfg.r_gentle)] + [dict(A0=a, r=cfg.r_gentle) for a in down]) if forced else \
               [dict(r=cfg.r_more[0]), dict(A0=min(a0 * cfg.a_factor, cap), r=cfg.r_window),
                dict(A0=min(a0 * cfg.a_factor, cap), r=cfg.r_more[0])]
        for kw in plan:
            if budget.left() < 8:
                break
            s = yield from measure(ctx, budget, cfg, **kw)
            tried.append(s)
            if clean(s, cfg):
                break
            if not force_ok(s, cfg) and s["r"] >= cfg.r_window - 1e-9:
                force_fail_A0 = min(force_fail_A0, s["A0"])
    if not clean(s, cfg):
        att = [x for x in tried if algo_b.att_ok(x, cfg)]
        if att:   # most tracking reserve among the lines within rel_f99 x the lowest f99 measured
            f_lo = min(x.get("f99", 0) for x in att)
            near = [x for x in att if x.get("f99", 0) <= cfg.rel_f99 * max(f_lo, 0.0)] or att
            best = max(near, key=lambda x: x["A0"] * (1 - x["r"]))
        else:
            best = min(tried, key=lambda x: (x["nonatt"] > 0, x.get("f99", 0), x.get("fmax", 0)))
        log(f"  C3B3: no point within the absolute force limits at {ctx.inst.probe}: {why(best, cfg)}")
        return dict(feasible=False, A0=best["A0"], r=best["r"], line=best, tried=tried, attractive=bool(att))
    good, rungs, above_force, below_force = s, [s], False, False
    while good["r"] >= cfg.r_window - 1e-9 and budget.left() > 10:
        nxt = good["A0"] * cfg.a_factor
        if nxt > cap * 1.001 or nxt >= force_fail_A0 * 0.999:
            above_force = nxt >= force_fail_A0 * 0.999
            break
        s = yield from measure(ctx, budget, cfg, A0=nxt, r=good["r"])
        tried.append(s)
        if not clean(s, cfg):
            above_force = not force_ok(s, cfg)
            yield ctx.set(A0=good["A0"], r=cfg.r_engage)
            budget.used += 1
            break
        good = s
        rungs.append(s)
    for r in cfg.r_more:
        if r >= good["r"] or budget.left() < 9:
            continue
        s = yield from measure(ctx, budget, cfg, A0=good["A0"], r=r)
        tried.append(s)
        if not clean(s, cfg):
            below_force = not force_ok(s, cfg)
            break
        good = s
    if above_force and below_force and len(rungs) >= 2:
        log(f"  C3B3: {good['A0']/NM:.1f} nm sits on the force boundary (both neighbours failed); "
            f"one rung back to {rungs[-2]['A0']/NM:.1f} nm")
        good = rungs[-2]
    log(f"  C3B3: window A0 {good['A0']/NM:.1f} nm r {good['r']:.2f} (relief {good['p2p']/NM:.1f} nm)")
    return dict(feasible=True, A0=good["A0"], r=good["r"], line=good, tried=tried, boundary_step=above_force and
                below_force and len(rungs) >= 2)


def gain_steps(ctx, budget, cfg, w):
    """algo_b.gain_steps without the peak-force re-measure: a spike after a gain step fails."""
    g, last = cfg.gains[0], w["line"]
    if abs(ctx.gain - g) > 1e-9 or abs(ctx.r - w["r"]) > 1e-9 or abs(ctx.A0 - w["A0"]) > 1e-12:
        last = yield from measure(ctx, budget, cfg, A0=w["A0"], r=w["r"], gain=g)
    info = []
    for g_next in cfg.gains[1:]:
        if budget.left() < 7:
            break
        s = yield from measure(ctx, budget, cfg, recheck=False, gain=g_next)
        ok = clean(s, cfg, ref=last) and (s.get("amp_err") or 0) <= 0.97 * (last.get("amp_err") or 1e9)
        info.append(dict(gain=g_next, ok=ok, amp_err=s.get("amp_err"), fmax=s.get("fmax"), why=why(s, cfg, last)))
        if not ok:
            s = yield from measure(ctx, budget, cfg, gain=g)
            last = s if clean(s, cfg) else last
            break
        g, last = g_next, s
    return g, last, info


def procedure(cfg: Config | None = None, log=print):
    cfg = cfg or Config()

    def proc(ctx):
        budget = Budget(cfg.budget)
        w = yield from window(ctx, budget, cfg, log)
        c, limits = cfg, "absolute"
        if not w["feasible"]:
            g = w["line"]
            if not w.get("attractive"):
                yield ctx.set(A0=w["A0"], r=w["r"])
                return dict(feasible=False, A0=w["A0"], r=w["r"], gain=ctx.gain, rate=ctx.lines[0]["rate"],
                            reason="no attractive operating point", force_limits="none", tuning_lines=budget.used,
                            f99_max=cfg.f99_max, fmax_max=cfg.fmax_max,
                            tuning_sim_seconds=sum(s["sim_seconds"] for s in ctx.lines))
            f99m = max(cfg.f99_max, cfg.rel_f99 * g.get("f99", 0))
            fmm = max(cfg.fmax_max, cfg.rel_fmax * g.get("fmax", 0))
            c = replace(cfg, f99_max=f99m, fmax_max=fmm,
                        headroom=min(1.0, max(cfg.headroom, 1.1 * g.get("fmax", 0) / fmm)))
            limits = "relative"
            w = {**w, "line": g}
            log(f"  C3B3: continuing with relative force limits f99 {f99m/1e-9:.2f} nN, peak {fmm/1e-9:.2f} nN")
        gain, ref, ginfo = yield from gain_steps(ctx, budget, c, w)
        lo, hi, steps = yield from algo_b.speed_search(ctx, budget, c, ref, log)
        out = algo_b.finish(ctx, c, w, gain, lo, hi, steps, ginfo, budget)
        out.update(feasible=w["feasible"], force_limits=limits, f99_max=c.f99_max, fmax_max=c.fmax_max,
                   boundary_step=w.get("boundary_step", False))
        log(f"  C3B3: fastest good {lo:.2f} Hz (first bad {hi}), final {out['rate']:.2f} Hz ({limits} force limits)")
        return out
    return proc
