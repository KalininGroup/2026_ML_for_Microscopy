"""Challenge 3, algorithm B: physics-informed boundary search for the fastest attractive scan.

What A's saved runs showed (scripts/c3x_offline.py), and what B does about it:

* A spent 22-48 tuning lines (21-42 s of instrument time, more than its whole frame saving:
  0.61-0.79x of one default 1 Hz frame end to end).  Its window ladder started at 3 nm and
  walked up to 58 nm, past the repulsive onset, then dropped back 2x in one step (the 242
  and 214 nN tuning peaks on c02 and c07).  B starts at the 9.15 nm rung (A's choice on tall
  samples; scaled sqrt(k/3.43) for other levers, as the C2 critical amplitude scaled),
  climbs one rung at a time, never above 27.9 nm x sqrt(k/3.43) (A's largest choice), and
  only steps back by one rung.
* A searched for the gain cliff (33-56 in attractive mode) and crossed it (95-135 nN).
  B steps the gain 15 -> 19.5 -> 24 and stops at the first sign of trouble.
* A's lag-1 test stopped the gain at 7.5 on the flat sample (noise, the C2/B2 lesson) and
  its 85 % relief rule then judged a 1 nm flat surface.  B uses the growth rule and skips
  the relief test when the reference relief is below 3 nm.
* Speed: geometric expansion x1.6 from 2x the requested rate, then geometric bisection
  sqrt(lo*hi) while hi/lo > 1.25; a fidelity failure first buys tracking reserve (r - 0.1,
  once, down to 0.3), a force/interaction failure does not.

Acceptance of one line (frozen before the live benchmark; ``ok``):
  attractive   no non-attractive reading other than the first/turnaround pixels, and at most
               5 % of readings with the amplitude halfway back to free (brief downhill
               excursions; the smoke test on c01 showed 7/256 on a fully attractive line);
  force        f99 <= 2 nN and peak <= 6 nN (A's engineering thresholds); a failure only on
               the peak, on a line right after a change, is re-measured once;
  stable       no oscillation by the growth rule;
  fidelity     (speed stage) trace-retrace RMS <= max(3 x ref, ref + 0.5 nm) (A's rule) and,
               if the reference relief is >= 3 nm, relief >= 85 % of the reference (A's rule).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from afmac.c3x import features

NM, NN = 1e-9, 1e-9


@dataclass
class Config:
    a_start: float = 9.15 * NM       # AC240; x sqrt(k/3.43) for other levers
    a_cap: float = 27.9 * NM         # AC240; same scaling
    a_factor: float = 1.45
    r_engage: float = 0.9
    r_window: float = 0.7
    r_gentle: float = 0.8
    r_more: tuple = (0.5, 0.35)       # tried in order at the chosen A0 for more reserve
    gains: tuple = (15.0, 19.5, 24.0)
    f99_max: float = 2e-9
    fmax_max: float = 6e-9
    tl_frac: float = 0.05            # readings with the amplitude halfway back to free, per line
    tr_factor: float = 3.0
    tr_add: float = 0.5 * NM
    relief_keep: float = 0.85
    relief_min: float = 3 * NM       # below this the relief test is skipped (flat: noise)
    speed_first: float = 2.0
    speed_factor: float = 1.6
    bracket: float = 1.25
    r_floor: float = 0.3
    final_margin: float = 0.9
    headroom: float = 0.6            # final rate from a good line with peak <= 0.6 x fmax_max
    gain_cut: float = 0.7
    budget: int = 24                 # tuning lines


def _scale(inst):
    return math.sqrt(inst.k / 3.43)


def att_ok(s, cfg):
    bad = s["nonatt"] - s["classes"].get("first_pixel", 0) - s["classes"].get("turnaround", 0)
    tl = s.get("tracking_loss_frac") or 0.0
    return bad <= 0 and tl <= cfg.tl_frac


def force_ok(s, cfg, peak=True):
    return s.get("f99", 0.0) <= cfg.f99_max and (not peak or s.get("fmax", 0.0) <= cfg.fmax_max)


def clean(s, cfg, ref=None):
    return att_ok(s, cfg) and force_ok(s, cfg) and not features.oscillating(s, ref)


def fid_ok(s, ref, cfg):
    if ref is None:
        return True
    if s["tr_rt"] > max(cfg.tr_factor * ref["tr_rt"], ref["tr_rt"] + cfg.tr_add):
        return False
    if ref["p2p"] >= cfg.relief_min and s["p2p"] < cfg.relief_keep * ref["p2p"]:
        return False
    return True


def why(s, cfg, ref=None, fid=False):
    out = []
    if not att_ok(s, cfg):
        out.append("non-attractive" if s["nonatt"] else "tracking loss")
    if not force_ok(s, cfg):
        out.append("force")
    if features.oscillating(s, ref):
        out.append("oscillation")
    if fid and not fid_ok(s, ref, cfg):
        out.append("fidelity")
    return out


class Budget:
    def __init__(self, n):
        self.n, self.used = n, 0

    def left(self):
        return self.n - self.used


def measure(ctx, budget, cfg, ref=None, **kw):
    """One line; if it fails only on the peak force right after a change, one more line."""
    s = yield ctx.set(**kw)
    budget.used += 1
    if s["changed"] and att_ok(s, cfg) and force_ok(s, cfg, peak=False) and not force_ok(s, cfg) \
            and budget.left() > 0:
        s = yield ctx.set()
        budget.used += 1
    return s


def window(ctx, budget, cfg, log=print):
    """Attractive operating point: (A0, r) and the measured relief."""
    sc = _scale(ctx.inst)
    a0, cap = cfg.a_start * sc, cfg.a_cap * sc
    rungs_down = [a0 / cfg.a_factor ** i for i in (1, 2)]
    yield ctx.set(A0=a0, r=cfg.r_engage, gain=cfg.gains[0])                  # engage gently
    budget.used += 1
    s = yield from measure(ctx, budget, cfg, A0=a0, r=cfg.r_window)
    tried = [s]
    if not clean(s, cfg):
        # the remedy depends on the cause: force -> gentler (higher r, then smaller A0);
        # tracking loss / non-attractive without force -> more reserve (lower r, then larger A0)
        forced = not force_ok(s, cfg)
        plan = ([dict(r=cfg.r_gentle)] + [dict(A0=a, r=cfg.r_gentle) for a in rungs_down]) if forced else \
               [dict(r=cfg.r_more[0]), dict(A0=min(a0 * cfg.a_factor, cap), r=cfg.r_window),
                dict(A0=min(a0 * cfg.a_factor, cap), r=cfg.r_more[0])]
        for kw in plan:
            if budget.left() < 8:
                break
            s = yield from measure(ctx, budget, cfg, **kw)
            tried.append(s)
            if clean(s, cfg):
                break
    if not clean(s, cfg):
        best = min(tried, key=lambda x: (x["nonatt"] > 0, x.get("f99", 0), x.get("fmax", 0)))   # gentlest attractive
        log(f"  C3B: no clean attractive point at {ctx.inst.probe}: {why(best, cfg)}")
        return dict(feasible=False, A0=best["A0"], r=best["r"], line=best, tried=tried)
    good = s
    while good["r"] >= cfg.r_window - 1e-9 and good["A0"] * cfg.a_factor <= cap * 1.001 and budget.left() > 10:
        s = yield from measure(ctx, budget, cfg, A0=good["A0"] * cfg.a_factor, r=good["r"])
        tried.append(s)
        if not clean(s, cfg):
            yield ctx.set(A0=good["A0"], r=cfg.r_engage)                     # step back one rung, gently
            budget.used += 1
            break
        good = s
    for r in cfg.r_more:                                                   # more tracking reserve
        if r >= good["r"] or budget.left() < 9:
            continue
        s = yield from measure(ctx, budget, cfg, A0=good["A0"], r=r)
        tried.append(s)
        if not clean(s, cfg):
            break
        good = s
    log(f"  C3B: window A0 {good['A0']/NM:.1f} nm r {good['r']:.2f} (relief {good['p2p']/NM:.1f} nm)")
    return dict(feasible=True, A0=good["A0"], r=good["r"], line=good, tried=tried)


def gain_steps(ctx, budget, cfg, w):
    """Raise the gain while the loop stays clean and the amplitude error falls."""
    g, last = cfg.gains[0], w["line"]
    if abs(ctx.gain - g) > 1e-9 or abs(ctx.r - w["r"]) > 1e-9 or abs(ctx.A0 - w["A0"]) > 1e-12:
        last = yield from measure(ctx, budget, cfg, A0=w["A0"], r=w["r"], gain=g)   # back at the window point
    info = []
    for g_next in cfg.gains[1:]:
        if budget.left() < 7:
            break
        s = yield from measure(ctx, budget, cfg, gain=g_next)
        ok = clean(s, cfg, ref=last) and (s.get("amp_err") or 0) <= 0.97 * (last.get("amp_err") or 1e9)
        info.append(dict(gain=g_next, ok=ok, amp_err=s.get("amp_err"), fmax=s.get("fmax"), why=why(s, cfg, last)))
        if not ok:
            s = yield from measure(ctx, budget, cfg, gain=g)                  # back to the last good gain
            last = s if clean(s, cfg) else last
            break
        g, last = g_next, s
    return g, last, info


def step(ctx, rate, s, reasons, **extra):
    return dict(rate=rate, r=ctx.r, gain=ctx.gain, ok=not reasons, why=reasons, tr_rt=s["tr_rt"], p2p=s["p2p"],
                f99=s.get("f99"), fmax=s.get("fmax"), amp_err=s.get("amp_err"), **extra)


def remedy(ctx, budget, cfg, ref, rate, reasons, used, steps):
    """One cause-specific retry per tuning run at the same rate (both kept in ``steps``):
    fidelity only    -> more tracking reserve (r - 0.1, not below r_floor);
    oscillation only -> gain x 0.7 (the loop rang at speed: dev c04, flat, at gain 24).
    Undone with one line if it does not help.  Returns the reasons after the retry."""
    if budget.left() <= 0:
        return reasons
    if reasons == ["fidelity"] and "r" not in used and ctx.r - 0.1 >= cfg.r_floor - 1e-9:
        used.add("r")
        kw, undo, tag = dict(r=ctx.r - 0.1), dict(r=ctx.r), "reserve_cut"
    elif reasons == ["oscillation"] and "gain" not in used:
        used.add("gain")
        kw, undo, tag = dict(gain=ctx.gain * cfg.gain_cut), dict(gain=ctx.gain), "gain_cut"
    else:
        return reasons
    s = yield from measure(ctx, budget, cfg, ref=ref, **kw)
    new = why(s, cfg, ref, fid=True)
    steps.append(step(ctx, rate, s, new, **{tag: True}))
    if new:
        yield ctx.set(**undo)
        budget.used += 1
    return new


def speed_search(ctx, budget, cfg, ref, log=print):
    """Geometric expansion then bisection of the scan rate at fixed (A0, gain)."""
    rate0 = ref["rate"]
    lo, hi = rate0, None
    rate = min(rate0 * cfg.speed_first, 10.0)
    steps, used = [], set()
    while budget.left() > 0 and rate > lo * 1.001:
        s = yield from measure(ctx, budget, cfg, ref=ref, rate=rate)
        reasons = why(s, cfg, ref, fid=True)
        steps.append(step(ctx, rate, s, reasons))
        reasons = yield from remedy(ctx, budget, cfg, ref, rate, reasons, used, steps)
        if not reasons:
            lo = rate
            if hi is None:
                if rate >= 10.0 - 1e-9:
                    break
                rate = min(rate * cfg.speed_factor, 10.0)
                continue
        else:
            hi = rate
        if hi is None or hi / lo <= cfg.bracket:
            break
        rate = math.sqrt(lo * hi)
    return lo, hi, steps


def finish(ctx, cfg, w, gain, lo, hi, steps, ginfo, budget):
    """Final settings from a MEASURED good line: the fastest good rate whose line peak force
    left headroom (<= headroom x the 6 nN cap; one pixel's peak scatters: dev c05 went from
    4.4 nN in tuning to 7.1 nN in the frame), times final_margin."""
    rate0 = ctx.lines[0]["rate"]
    good = [st for st in steps if st["ok"] and (st.get("fmax") or 0) <= cfg.headroom * cfg.fmax_max]
    pick = max(good, key=lambda st: st["rate"]) if good else None
    if pick is None or pick["rate"] <= rate0 * 1.001:
        final, r_final, g_final = rate0, w["r"], gain
    else:
        final, r_final, g_final = max(rate0, cfg.final_margin * pick["rate"]), pick["r"], pick["gain"]
    return dict(feasible=w["feasible"], A0=w["A0"], r=r_final, r_window=w["r"], gain=g_final, rate=final,
                fastest_ok=lo, fastest_with_headroom=pick["rate"] if pick else rate0, first_bad=hi,
                speed_steps=steps, gain_steps=ginfo, relief_ref=w["line"]["p2p"],
                tuning_lines=budget.used, tuning_sim_seconds=sum(s["sim_seconds"] for s in ctx.lines))


def procedure(cfg: Config | None = None, log=print):
    cfg = cfg or Config()

    def proc(ctx):
        budget = Budget(cfg.budget)
        w = yield from window(ctx, budget, cfg, log)
        if not w["feasible"]:
            yield ctx.set(A0=w["A0"], r=w["r"])
            return dict(feasible=False, A0=w["A0"], r=w["r"], gain=ctx.gain, rate=ctx.lines[0]["rate"],
                        reason="no clean attractive operating point", tuning_lines=budget.used,
                        tuning_sim_seconds=sum(s["sim_seconds"] for s in ctx.lines))
        gain, ref, ginfo = yield from gain_steps(ctx, budget, cfg, w)
        lo, hi, steps = yield from speed_search(ctx, budget, cfg, ref, log)
        out = finish(ctx, cfg, w, gain, lo, hi, steps, ginfo, budget)
        log(f"  C3B: fastest good {lo:.2f} Hz (first bad {hi}), final {out['rate']:.2f} Hz")
        return out
    return proc
