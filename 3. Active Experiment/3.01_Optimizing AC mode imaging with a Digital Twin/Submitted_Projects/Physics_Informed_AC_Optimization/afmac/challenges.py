"""The five AC-mode challenges.

Every algorithm works on whatever sample and scan the account is set to: it changes only
scan, tune and force settings (never Sample settings, which the evaluator randomizes). Each
runs in three stages:

1. ``prepare_ac``: auto-tune and phase centring (free phase = 90 deg), ~5 s;
2. a held *tuning image* (same scan size, points and rate; slow axis squeezed 8:1) whose
   lines are spent on a search written as a generator (``engine.run_procedure``);
3. the *final image*, scanned with the chosen settings under a line-by-line guard.

Control uses the instrument channels (Height, Amplitude, Phase) plus MaxForce/MinForce,
which the challenge makes available.  Truth is used only to score.
"""
from __future__ import annotations

import time

import numpy as np

from . import core, engine
from .client import SmartAFM

NM = 1e-9


# ============================================================ shared searches
def _stable_rel(prev, s, tr_floor):
    """A line counts as stable if trace and retrace still agree (no switching/ringing)."""
    return s["tr_rt"] <= max(3.0 * tr_floor, tr_floor + 0.4 * NM)


def goto(ctx, A0, r, **kw):
    """Move to (A0, r). Lowering the drive while the setpoint drops at once makes the loop
    push the tip into the surface until the oscillation decays (100+ nN spikes): when A0
    falls, scan one near-free line first."""
    if A0 < 0.85 * ctx.A0:
        yield ctx.set(A0=A0, r=0.95, **kw)
    s = yield ctx.set(A0=A0, r=r, **kw)
    return s


def gain_ramp(ctx, accept, g_start=10.0, factor=1.3, g_max=100.0, backoff=0.7):
    """Raise the integral gain line by line until the loop shows its stability limit
    (amplitude error no longer falls as 1/gain, anti-correlated error) or ``accept`` fails;
    settle at ``backoff`` x the first bad gain (never above the last good one)."""
    g, prev, good, bad = g_start, None, None, None
    while g <= g_max + 1e-9:
        s = yield ctx.set(gain=g)
        if engine.oscillating(prev, s) or not accept(s):
            bad = g
            break
        prev, good = s, g
        g *= factor
    if good is None:                       # even the first gain failed: go lower
        good = g_start / 2
        bad = g_start
    chosen = good if bad is None else min(good, backoff * bad)
    return float(chosen), dict(gain_last_good=good, gain_first_bad=bad)


def amplitude_ladder(inst: core.Instrument, lo=3 * NM, hi=150 * NM, factor=1.45):
    lo = max(lo, 0.012 / 0.3 * inst.amp_invols)            # setpoint >= 0.01 V at r = 0.3
    hi = min(hi, 9.5 * inst.m_per_drive_volt)               # drive <= 10 V
    out, a = [], lo
    while a <= hi:
        out.append(a)
        a *= factor
    return out


# ================================================================= final scan
class Guard:
    """Final image: start from the tuned settings; per line, keep the constraint."""
    name = "guard"

    def __init__(self, inst, A0, r, gain, rate, check, r_bounds=(0.2, 0.95), relax=None,
                 relax_after=8, step=0.05, slow_at_ceiling=False):
        self.inst, self.A0, self.r, self.gain, self.rate = inst, A0, r, gain, rate
        self.r0 = r
        self.slow_at_ceiling = slow_at_ceiling
        self.check = check            # check(stats) -> -1 (back off), 0 (hold), +1 (may relax)
        self.r_bounds, self.relax, self.relax_after, self.step = r_bounds, relax, relax_after, step
        self.clean = 0
        self.history = []
        self.prev = None
        self.f_ref = None             # typical peak force of the first lines

    def settings(self):
        return {**self.inst.scan_for(self.A0, self.r), "gain": self.gain, "scan_rate": self.rate}

    def start(self, scan):
        return {**scan, **self.settings()}

    def update(self, line):
        s = core.line_stats(line, A_sp=self.r * self.A0, A0=self.A0)
        s["gain"] = self.gain
        verdict = self.check(s)
        action = "hold"
        if engine.oscillating(self.prev, s) and s.get("lag1") is not None and s["lag1"] < -0.15:
            self.gain *= 0.8
            action = "gain cut"
        elif self.f_ref is not None and s.get("fmax", 0) > max(3 * self.f_ref, 1e-9):
            self.gain *= 0.7                               # a force spike: loop near its limit
            action = "gain cut (force spike)"
        if s.get("fmax") is not None and len(self.history) < 3:
            self.f_ref = s["fmax"] if self.f_ref is None else max(self.f_ref, s["fmax"])
        if verdict < 0 and self.slow_at_ceiling and self.r >= self.r_bounds[1] - 1e-9 and self.rate > 0.1:
            self.rate *= 0.7                               # already at the gentlest setpoint
            action += ", slow"
        if verdict < 0:
            self.clean = 0
            self.r = float(np.clip(self.r + self.relax_dir() * self.step, *self.r_bounds))
            action += ", back off"
        elif verdict > 0:
            self.clean += 1
            if self.relax is not None and self.clean >= self.relax_after and \
                    (self.r - self.r0) * self.relax_dir() > 1e-6:
                self.r -= self.relax_dir() * self.step / 2
                self.clean = 0
                action += ", relax"
        self.prev = s
        self.history.append(dict(number=s["number"], r=self.r, gain=self.gain, verdict=verdict,
                                 fmax=s.get("fmax"), phase_min=s.get("phase_min"),
                                 phase_max=s.get("phase_max"), action=action))
        return self.settings()

    def relax_dir(self):
        """+1: backing off means raising r (force limits, attractive); -1: lowering r."""
        return +1 if self.relax in (None, "up") else -1

    def report(self):
        return {"guard": self.history}


def _final(twin, inst, scan, A0, r, gain, rate, check, log, relax="up", r_bounds=(0.2, 0.95),
           slow_at_ceiling=False):
    g = Guard(inst, A0, r, gain, rate, check, relax=relax, r_bounds=r_bounds, slow_at_ceiling=slow_at_ceiling)
    res = core.run_held(twin, {**scan, "scan_rate": rate}, g, log=log)
    res["instrument"] = inst
    return res


def _present_scan(twin, scan):
    sc = core.summary(twin)["settings"]["scan"]
    base = {k: sc[k] for k in ("scan_size", "points", "lines", "scan_rate", "scan_angle", "frame", "aspect")}
    return {**base, **(scan or {})}


def _summarize(name, res, extra, t0):
    res.update(challenge=name, total_seconds=time.time() - t0, **extra)
    return res


# ========================================================== 1. force-limited
def best_image_under_force(twin: SmartAFM, f_max: float, scan: dict | None = None,
                           margin: float = 0.5, log=print) -> dict:
    """Challenge 1: the best image whose peak tip-sample force (MaxForce) stays <= f_max.

    Tuning: for each free amplitude A0 (geometric ladder, small first) walk the setpoint
    ratio r down from 0.9 while the line's peak force stays below ``margin`` x f_max. The
    tracking reserve A0(1-r) - how far the surface may drop before the tip loses it - is
    what decides edge fidelity; once it covers the measured relief, more A0 only adds force
    and blur.  Choose the smallest A0 whose reserve covers 1.3 x relief (else the largest
    reserve), then ramp the gain to just below the loop's stability limit. Final image:
    the guard raises r by 0.05 whenever a line's peak force passes 0.75 f_max.

    The margins are wide because a line's peak force is one pixel's worst case: on the
    benchmark it scattered up to 3x above the same settings' typical line peak."""
    t0 = time.time()
    scan = _present_scan(twin, scan)
    inst = prepare_ac(twin, log)
    ctx = engine.Ctx(inst, scan, log)
    lim = margin * f_max

    def ladder(ctx, rate, relief, tr_floor):
        recs, g0 = [], 15.0
        for A0 in amplitude_ladder(inst):
            any_ok = False
            for r in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
                s = yield ctx.set(A0=A0, r=r, gain=g0, rate=rate)
                relief = s["height_p2p"] if relief is None else max(relief, s["height_p2p"])
                tr_floor = s["tr_rt"] if tr_floor is None else min(tr_floor, s["tr_rt"])
                ok = s["fmax"] <= lim and _stable_rel(None, s, tr_floor)
                if not ok:
                    # one line's peak force is a noisy, single-pixel number (near the
                    # meniscus floor it jitters 0.25-0.6 nN at fixed settings): measure the
                    # same setting once more before ending the walk on it
                    s = yield ctx.set()
                    ok = s["fmax"] <= lim and _stable_rel(None, s, tr_floor)
                if not ok:
                    break
                any_ok = True
                recs.append(dict(A0=A0, r=r, fmax=s["fmax"], reserve=A0 * (1 - r), tr_rt=s["tr_rt"], rate=rate))
                if A0 * (1 - r) >= 1.3 * relief + 1 * NM:
                    break                                  # enough reserve at this A0
            if not any_ok:
                break                                      # larger A0 only taps harder
            if recs and recs[-1]["A0"] == A0 and recs[-1]["reserve"] >= 1.3 * relief + 1 * NM:
                break
        return recs, relief, tr_floor

    def proc(ctx):
        relief, tr_floor, g0 = None, None, 15.0
        rate = scan["scan_rate"]
        for _ in range(3):                                 # too forceful even at the gentlest:
            recs, relief, tr_floor = yield from ladder(ctx, rate, relief, tr_floor)
            if recs:                                       # edge impacts scale with tip speed,
                break                                      # so halve the line rate (up to 4x)
            rate /= 2
            yield from goto(ctx, amplitude_ladder(inst)[0], 0.95, rate=rate)
        if not recs:                                       # nothing below the limit: gentlest
            A0, r = amplitude_ladder(inst)[0], 0.9
            pick = dict(A0=A0, r=r, feasible=False, rate=rate)
        else:
            need = 1.3 * relief + 1 * NM
            enough = [c for c in recs if c["reserve"] >= need]
            pick = min(enough, key=lambda c: (c["A0"], -c["r"])) if enough else \
                max(recs, key=lambda c: (c["reserve"], -c["fmax"]))
            pick = dict(pick, feasible=True)
        # one 0.05 step of margin above the force frontier: the branch can flip at edges
        r_use = min(0.95, pick["r"] + (0.05 if pick.get("feasible") else 0.0))
        s0 = yield from goto(ctx, pick["A0"], r_use)
        t0_ = s0.get("touch", 0.0)
        gain, ginfo = yield from gain_ramp(
            ctx, lambda s: s["fmax"] <= lim and s.get("touch", 0) <= max(1.5 * t0_, t0_ + 0.15),
            g_start=g0, backoff=0.5)
        s = yield ctx.set(gain=gain)
        while s["fmax"] > lim and ctx.r < 0.95:            # verify; back off if needed
            s = yield ctx.set(r=min(0.95, ctx.r + 0.05))
        return dict(pick, r=ctx.r, gain=gain, relief=relief, candidates=recs, **ginfo)

    choice, runs = engine.run_procedure(twin, ctx, proc, log=log, max_images=6)
    log(f"C1 choice: A0 {choice['A0']/NM:.1f} nm r {choice['r']:.2f} gain {choice['gain']:.1f} "
        f"(relief {choice['relief']/NM:.1f} nm) after {len(ctx.lines)} tuning lines")

    def check(s):
        if s["fmax"] > 0.75 * f_max:
            return -1
        return 1 if s["fmax"] < 0.4 * f_max else 0

    res = _final(twin, inst, scan, choice["A0"], choice["r"], choice["gain"], choice["rate"],
                 check, log, relax="up", slow_at_ceiling=True)
    return _summarize("best_image_under_force", res,
                      dict(f_max=f_max, choice=choice, tuning_runs=runs, tuning_lines=ctx.lines), t0)


# ========================================================= 2. lowest-force repulsive
def lowest_force_repulsive(twin: SmartAFM, scan: dict | None = None, phase_margin: float = 3.0,
                           log=print) -> dict:
    """Challenge 2: stable repulsive-regime imaging (phase < 90 deg on every pixel, with the
    free phase centred at 90) at the lowest peak force.

    The repulsive branch exists only above a critical free amplitude, and the peak force
    grows with A0 and with how far the setpoint sits below the attractive-to-repulsive
    transition.  So: climb A0; at each, walk r down until a line is repulsive on every
    pixel (phase < 90 - margin) and a second line confirms it; note its peak force.  Stop
    climbing once the force at the transition has risen twice.  Choose the lowest-force
    point, then one extra step down in r (0.05) as the stability margin.  Final image: the
    guard pushes r down if any pixel flickers attractive, and creeps it back up after 8
    clean lines."""
    t0 = time.time()
    scan = _present_scan(twin, scan)
    inst = prepare_ac(twin, log)
    ctx = engine.Ctx(inst, scan, log)
    thr = 90.0 - phase_margin

    def repulsive(s):
        return s["phase_max"] < thr and s.get("touch", 0) >= 0.98

    def proc(ctx):
        found, rising = [], 0
        ladder = [a for a in amplitude_ladder(inst, lo=15 * NM, hi=400 * NM, factor=1.35)]
        g0 = 15.0
        for A0 in ladder:
            hit = None
            s = yield ctx.set(A0=A0, r=0.3, gain=g0)       # is the repulsive branch reachable?
            if s["rep_frac"] < 0.5:
                continue
            for r in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
                s = yield ctx.set(A0=A0, r=r, gain=g0)
                if repulsive(s):
                    s2 = yield ctx.set()                   # confirm: same settings again
                    if repulsive(s2):
                        hit = dict(A0=A0, r=r, fmax=max(s["fmax"], s2["fmax"]), phase_max=s2["phase_max"])
                        break
            if hit is None:
                continue
            found.append(hit)
            best = min(found, key=lambda c: c["fmax"])
            if hit is not best:
                rising += 1
                if rising >= 2:
                    break
            else:
                rising = 0
        if not found:
            return dict(feasible=False, A0=ladder[-1], r=0.3, gain=g0, candidates=found)
        best = min(found, key=lambda c: c["fmax"])
        # refine A0 once: the geometric midpoint below the best rung
        below = [a for a in ladder if a < best["A0"]]
        if below:
            A0 = float(np.sqrt(below[-1] * best["A0"]))
            yield from goto(ctx, A0, 0.9, gain=g0)
            for r in (0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
                s = yield ctx.set(A0=A0, r=r, gain=g0)
                if repulsive(s):
                    s2 = yield ctx.set()
                    if repulsive(s2) and max(s["fmax"], s2["fmax"]) < best["fmax"]:
                        best = dict(A0=A0, r=r, fmax=max(s["fmax"], s2["fmax"]), phase_max=s2["phase_max"])
                        found.append(best)
                    break
        r = max(0.15, best["r"] - 0.05)
        s0 = yield from goto(ctx, best["A0"], r, gain=g0)
        f0_ = max(s0["fmax"], best["fmax"])
        gain, ginfo = yield from gain_ramp(ctx, lambda s: repulsive(s) and s["fmax"] <= 1.3 * f0_,
                                           g_start=g0, backoff=0.5)
        s = yield ctx.set(gain=gain)
        while not repulsive(s) and ctx.r > 0.15:
            s = yield ctx.set(r=ctx.r - 0.05)
        return dict(feasible=True, A0=best["A0"], r=ctx.r, gain=gain, fmax_tuning=s["fmax"],
                    candidates=found, **ginfo)

    choice, runs = engine.run_procedure(twin, ctx, proc, log=log)
    log(f"C2 choice: A0 {choice['A0']/NM:.1f} nm r {choice['r']:.2f} gain {choice['gain']:.1f}")

    def check(s):
        if s["phase_max"] >= thr - 1.0 or s.get("touch", 1) < 0.98:
            return -1
        return 1 if s["phase_max"] < thr - 12 else 0

    res = _final(twin, inst, scan, choice["A0"], choice["r"], choice["gain"], scan["scan_rate"],
                 check, log, relax="down", r_bounds=(0.1, 0.95))
    return _summarize("lowest_force_repulsive", res,
                      dict(choice=choice, tuning_runs=runs, tuning_lines=ctx.lines), t0)


# ========================================================== 3. fastest attractive
def fastest_attractive(twin: SmartAFM, scan: dict | None = None, rate_max: float = 40.0,
                       touch_force: float = 2e-9, fidelity: float = 0.85, log=print,
                       spike_cap: float | None = None) -> dict:
    """Challenge 3: the fastest scan that stays in the attractive regime (phase > 90 on
    every pixel, almost no repulsive touches) and still records the surface.

    Speed in AM-AFM is limited by how fast the amplitude can report a drop of the surface
    (time constant 2Q/omega0) and by the error range A0(1-r) the loop has to act on. So:
    (a) at the requested rate find the attractive window: the largest reserve A0(1-r) that
    keeps every pixel attractive, confirmed twice; (b) ramp the gain to its limit; (c) raise
    the line rate x1.4 per step while the image keeps its relief (height p2p >= ``fidelity``
    x the slow value) and trace/retrace agree, lowering r by 0.05 to buy reserve when the
    relief starts to collapse; (d) scan the final image at 0.85 x the fastest good rate."""
    t0 = time.time()
    scan = _present_scan(twin, scan)
    inst = prepare_ac(twin, log)
    ctx = engine.Ctx(inst, scan, log)
    rate0 = scan["scan_rate"]
    spike_cap = spike_cap or 3 * touch_force

    def attractive(s):
        # the twin's own measure (phase > 90) on >= 98 % of pixels, and no real taps: near
        # free oscillation the phase hovers at 90 +- noise, and tall edges graze the tip
        return s["att_frac"] >= 0.98 and s.get("f99", 0) <= touch_force

    def clean(s):
        # also no isolated crash on a rising edge: the per-line peak force is the first
        # thing a too-high gain or rate gives away (f99 stays flat while fmax jumps x5-10)
        return (s["att_frac"] >= 0.995 and s.get("f99", 0) <= touch_force
                and s["fmax"] <= spike_cap)

    def proc(ctx):
        g0 = 15.0
        recs = []
        for A0 in amplitude_ladder(inst, hi=80 * NM):
            any_ok = False
            for r in (0.9, 0.7, 0.5, 0.3):
                s = yield ctx.set(A0=A0, r=r, gain=g0, rate=rate0)
                if not attractive(s):
                    break
                any_ok = True
                recs.append(dict(A0=A0, r=r, reserve=A0 * (1 - r), p2p=s["height_p2p"],
                                 tr_rt=s["tr_rt"]))
            if not any_ok and recs:
                break                  # past the window (small A0 may fail on tall relief)
        if not recs:
            return dict(feasible=False, A0=amplitude_ladder(inst)[0], r=0.9, gain=g0, rate=rate0)
        best = max(recs, key=lambda c: c["reserve"])
        # one step of safety in r: bistability makes the window edge unreliable
        r_safe = min(0.9, best["r"] + 0.1)
        s = yield from goto(ctx, best["A0"], r_safe, gain=g0)
        s = yield ctx.set()                                # confirm twice: bistability
        if not attractive(s):
            r_safe = min(0.9, r_safe + 0.1)
            yield ctx.set(r=r_safe)
        gain, ginfo = yield from gain_ramp(ctx, clean, g_start=g0, backoff=0.5)
        s = yield ctx.set(gain=gain)
        p2p0, tr0 = s["height_p2p"], s["tr_rt"]
        good = dict(rate=rate0, r=ctx.r, p2p=p2p0)
        rate = rate0
        r_floor = best["r"]
        while rate * 1.4 <= rate_max + 1e-9:
            rate *= 1.4
            s = yield ctx.set(rate=rate)
            while True:
                ok_att = clean(s)
                ok_fid = s["height_p2p"] >= fidelity * p2p0 and s["tr_rt"] <= max(3 * tr0, tr0 + 0.5 * NM)
                if ok_att and ok_fid:
                    break
                if ok_att and not ok_fid and ctx.r - 0.05 >= r_floor - 1e-9:
                    s = yield ctx.set(r=ctx.r - 0.05)       # buy tracking reserve
                    continue
                break
            if not (ok_att and ok_fid):
                break
            good = dict(rate=rate, r=ctx.r, p2p=s["height_p2p"])
        return dict(feasible=True, A0=best["A0"], r=good["r"], gain=gain, rate=good["rate"],
                    r_window=best["r"], p2p_slow=p2p0, candidates=recs, **ginfo)

    choice, runs = engine.run_procedure(twin, ctx, proc, log=log)
    rate = max(rate0, 0.85 * choice["rate"]) if choice["rate"] > rate0 else rate0
    log(f"C3 choice: A0 {choice['A0']/NM:.1f} nm r {choice['r']:.2f} gain {choice['gain']:.1f} "
        f"fastest good {choice['rate']:.2f} Hz -> final {rate:.2f} Hz")

    def check(s):
        if s["att_frac"] < 0.99 or s.get("f99", 0) > 1.5 * touch_force or s["fmax"] > 2 * spike_cap:
            return -1
        return 0

    res = _final(twin, inst, scan, choice["A0"], choice["r"], choice["gain"], rate, check, log,
                 relax="up", slow_at_ceiling=True)
    return _summarize("fastest_attractive", res,
                      dict(choice=choice, final_rate=rate, tuning_runs=runs, tuning_lines=ctx.lines), t0)


# ========================================================== 4. self-tuning feedback
class AdaptiveGain:
    """Final image for challenge 4: the gain keeps adapting.  A line with the oscillation
    signature cuts it by 20 %; 12 clean lines in a row try it 10 % higher (up to the ceiling
    found in tuning).  Peak force above the budget raises r."""
    name = "adaptive"

    def __init__(self, inst, A0, r, gain, ceiling, rate, f_budget):
        self.inst, self.A0, self.r, self.gain, self.ceiling = inst, A0, r, gain, ceiling
        self.rate, self.f_budget = rate, f_budget
        self.prev, self.clean, self.history = None, 0, []

    def settings(self):
        return {**self.inst.scan_for(self.A0, self.r), "gain": self.gain, "scan_rate": self.rate}

    def start(self, scan):
        return {**scan, **self.settings()}

    def update(self, line):
        s = core.line_stats(line, A_sp=self.r * self.A0, A0=self.A0)
        s["gain"] = self.gain
        action = "hold"
        if engine.oscillating(self.prev, s):
            self.ceiling = min(self.ceiling, self.gain)
            self.gain *= 0.8
            self.clean, action = 0, "gain cut"
        else:
            self.clean += 1
            if self.clean >= 12 and self.gain * 1.1 < 0.8 * self.ceiling:
                self.gain *= 1.1
                self.clean, action = 0, "gain up"
        if self.f_budget and s.get("fmax", 0) > self.f_budget:
            self.r = min(0.95, self.r + 0.05)
            action += ", r up"
        self.prev = s
        self.history.append(dict(number=s["number"], gain=self.gain, r=self.r, action=action,
                                 amp_err=s.get("amp_err_abs"), lag1=s.get("lag1"), fmax=s.get("fmax")))
        return self.settings()

    def report(self):
        return {"adaptive": self.history}


def self_tuning_feedback(twin: SmartAFM, scan: dict | None = None, f_budget: float = 5e-9,
                         log=print) -> dict:
    """Challenge 4: set up the feedback with no operator input - free amplitude, setpoint
    and integral gain - and keep it tuned during the scan.

    Operating point as in challenge 1 with a gentle default force budget (5 nN), so soft
    samples are not indented.  Gain: the critical (ultimate) gain is found by a geometric
    ramp that watches two instrument-only signatures of a loop at its limit - the amplitude
    error stops falling as 1/gain, or its pixel-to-pixel correlation turns negative (the
    loop rings at its own frequency) - and the gain is set to 0.6 x that (gain margin
    ~1.7, as Ziegler-Nichols). During the image the gain adapts line by line."""
    t0 = time.time()
    scan = _present_scan(twin, scan)
    inst = prepare_ac(twin, log)
    ctx = engine.Ctx(inst, scan, log)
    lim = 0.7 * f_budget if f_budget else np.inf

    def proc(ctx):
        recs, relief, tr_floor = [], None, None
        g0 = 10.0
        for A0 in amplitude_ladder(inst):
            any_ok = False
            for r in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
                s = yield ctx.set(A0=A0, r=r, gain=g0)
                relief = s["height_p2p"] if relief is None else max(relief, s["height_p2p"])
                tr_floor = s["tr_rt"] if tr_floor is None else min(tr_floor, s["tr_rt"])
                if s["fmax"] > lim or not _stable_rel(None, s, tr_floor):
                    break
                any_ok = True
                recs.append(dict(A0=A0, r=r, reserve=A0 * (1 - r), fmax=s["fmax"]))
                if A0 * (1 - r) >= 1.3 * relief + 1 * NM:
                    break
            if not any_ok and recs:
                break
            if recs and recs[-1]["A0"] == A0 and recs[-1]["reserve"] >= 1.3 * relief + 1 * NM:
                break
        need = 1.3 * (relief or 0) + 1 * NM
        enough = [c for c in recs if c["reserve"] >= need]
        pick = (min(enough, key=lambda c: (c["A0"], -c["r"])) if enough else
                max(recs, key=lambda c: c["reserve"])) if recs else \
            dict(A0=amplitude_ladder(inst)[0], r=0.8)
        yield from goto(ctx, pick["A0"], pick["r"], gain=g0)
        gain, ginfo = yield from gain_ramp(ctx, lambda s: s["fmax"] <= max(lim, 3 * pick.get("fmax", 0)),
                                           g_start=g0, factor=1.25, backoff=0.6)
        yield ctx.set(gain=gain)
        return dict(A0=pick["A0"], r=pick["r"], gain=gain, relief=relief, candidates=recs, **ginfo)

    choice, runs = engine.run_procedure(twin, ctx, proc, log=log)
    ceiling = choice.get("gain_first_bad") or 100.0
    log(f"C4 choice: A0 {choice['A0']/NM:.1f} nm r {choice['r']:.2f} gain {choice['gain']:.1f} "
        f"(first unstable {choice.get('gain_first_bad')})")
    ctl = AdaptiveGain(inst, choice["A0"], choice["r"], choice["gain"], ceiling, scan["scan_rate"], f_budget)
    res = core.run_held(twin, scan, ctl, log=log)
    res["instrument"] = inst
    return _summarize("self_tuning_feedback", res,
                      dict(choice=choice, tuning_runs=runs, tuning_lines=ctx.lines), t0)


def prepare_ac(twin, log=print):
    return core.prepare_ac(twin, log=log)


# ================================================================ baseline
def twin_defaults_image(twin: SmartAFM, scan: dict | None = None, log=print) -> dict:
    """Reference: AC Mode as an operator would start - auto-tune, the twin's default
    setpoint (0.8 V) and gain (30) - with no tuning."""
    t0 = time.time()
    scan = _present_scan(twin, scan)
    twin.put_settings(scan={"mode": "AC Mode", "phase_offset": 0.0})
    twin.tune(auto=True)
    twin._call("POST", "/api/tune/center_phase", {})
    res = core.run_held(twin, {**scan, "setpoint_ac": 0.8, "gain": 30.0}, core.Fixed(), log=log)
    res["challenge"] = "twin_defaults"
    res["total_seconds"] = time.time() - t0
    return res
