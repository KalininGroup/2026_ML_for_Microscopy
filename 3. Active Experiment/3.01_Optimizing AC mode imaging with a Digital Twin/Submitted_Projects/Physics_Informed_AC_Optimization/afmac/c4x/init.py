"""Initial tuning shared by C4 algorithms B, C and D (so their final-frame controllers start
from identical settings): a short operating-point search, then a gain ramp that stops
*before* the stability boundary instead of crossing it.

Why (saved A runs and the gain map, AC240):
* A's ramp (x1.25 from 10) crossed a sharp cliff on 6/8 samples: one line of 20-167 nN and
  err x 4-7.  Precursors on the line before were weak (err*K +0-13 %, lag1 -0.0..-0.2).
* The cliff gain falls with the free amplitude.  An empirical fit to every observed boundary
  is K_c ~ 160 / sqrt(A0 / nm) (A0 9.1 nm: 48-60; 15: 30-45; 19-28: 30.5-38; 40: 20-30).
  B uses 0.8 x this as an *estimated* ceiling (observed boundaries lie at 0.83-1.2 x the fit) (reported as estimated, never as observed).
  The fit is from AC240 at 1 Hz; on other probes or rates it is unverified.
* In the stable region err = a / K, so the benefit of each step is known in advance:
  +25 % gain = -20 % amplitude error.  Small steps near the ceiling cost little.
* A force reading during the ramp is attributed to the gain only if it does not also appear
  when the previous (accepted) gain is re-measured: on the blazed sample the 18-42 nN wall
  impacts occurred at a constant gain of 10 and A rejected the gain for them.

Operating point (4-9 lines): A0 starts at 13.3 nm on AC240 (x sqrt(3.43/k) on other levers,
equal oscillation energy, at least 4 nm); lines at r 0.9 (engage), 0.7, 0.5 at gain 10.
Take the most reserve A0(1 - r) whose peak force is <= 0.7 x budget without tracking loss; one
rung down after a force failure (up to two), one rung up if tracking is lost or the error is
large and the force allows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from afmac.c4x import states

NM, NN = 1e-9, 1e-9


@dataclass
class InitConfig:
    f_budget: float = 5 * NN
    a_start: float = 13.3 * NM
    a_min: float = 4 * NM
    a_factor: float = 1.45
    g0: float = 10.0
    kc_coef: float = 160.0          # K_c ~ kc_coef / sqrt(A0/nm), AC240 fit
    ceiling_frac: float = 0.8
    step_far: float = 1.25
    step_near: float = 1.12
    near_frac: float = 0.6          # x ceiling: switch to small steps
    margin: float = 0.85            # final-frame gain = margin x highest verified gain
    warn_growth: float = 1.12
    sev_growth: float = 2.0
    hf_rise: float = 0.1
    lag1_drop: float = 0.15
    ring_rise: float = 1.2
    loss_frac: float = 0.02
    big_err_rel: float = 0.15
    min_err_rel: float = 0.002
    max_lines: int = 30


def kc_prior(A0, cfg):
    return cfg.kc_coef / math.sqrt(max(A0 / NM, 1e-3))


def _ok_force(s, cfg):
    """Robust force test: the 99th percentile within 0.7 x budget and no spike above 3 x budget
    (single-pixel wall impacts are tested for reproducibility separately)."""
    return (s.get("f99") or 0) <= 0.7 * cfg.f_budget and (s.get("fmax") or 0) <= 3 * cfg.f_budget


def _loss(s, cfg):
    return (s.get("tracking_loss_frac") or 0) > cfg.loss_frac


def operating_point(ctx, cfg, log=print):
    sc = math.sqrt(3.43 / ctx.inst.k)
    a0 = max(cfg.a_start * sc, cfg.a_min)
    tried, choice = [], None
    for step in range(3):                      # start rung, up to 2 rungs down
        A0 = a0 / cfg.a_factor ** step
        if A0 < cfg.a_min * 0.999 and step:
            break
        yield ctx.set(A0=A0, r=0.9, gain=cfg.g0)              # engage near free
        ok = []
        for r in (0.7, 0.5):
            s = yield ctx.set(A0=A0, r=r, gain=cfg.g0)
            tried.append(s)
            if not _ok_force(s, cfg):
                break
            ok.append(s)
        if ok:
            choice = max(ok, key=lambda s: (not _loss(s, cfg), s["A0"] * (1 - s["r"])))
            break
    if choice is None:                         # nothing within 0.7 x budget: gentlest line seen
        choice = min(tried, key=lambda s: s.get("fmax") or 0)
        log(f"  C4init: no line within 0.7 x force budget; gentlest at A0 {choice['A0']/NM:.1f} nm r {choice['r']}")
    elif (_loss(choice, cfg) or (choice.get("amp_err_rel") or 0) > cfg.big_err_rel) and choice["r"] <= 0.5:
        up = choice["A0"] * cfg.a_factor
        s = yield ctx.set(A0=up, r=0.5, gain=cfg.g0)
        tried.append(s)
        if _ok_force(s, cfg) and (s.get("tracking_loss_frac") or 0) <= (choice.get("tracking_loss_frac") or 0):
            choice = s
    if abs(ctx.A0 - choice["A0"]) > 1e-15 or abs(ctx.r - choice["r"]) > 1e-9:
        if choice["A0"] < 0.85 * ctx.A0:
            yield ctx.set(A0=choice["A0"], r=0.9, gain=cfg.g0)
        choice = yield ctx.set(A0=choice["A0"], r=choice["r"], gain=cfg.g0)
        tried.append(choice)
    return choice, tried


def gain_ramp(ctx, cfg, first, log=print):
    """Ramp the integral gain from cfg.g0 at the chosen operating point; never knowingly cross
    the estimated ceiling; stop at the first precursor.  Returns (K_ok, info)."""
    ceiling = cfg.ceiling_frac * kc_prior(ctx.A0, cfg)
    acc = [first]
    K_ok, steps, stop, first_bad = ctx.gain, [], None, None
    topo_force = 0
    while True:
        ref = states.reference(acc)
        far = K_ok < cfg.near_frac * ceiling
        K = min(K_ok * (cfg.step_far if far else cfg.step_near), ceiling)
        if K <= K_ok * 1.02:
            stop = "estimated ceiling"
            break
        if (acc[-1].get("amp_err_rel") or 1) < cfg.min_err_rel:
            stop = "error already below 0.2 % of the setpoint"
            break
        if len(ctx.lines) >= cfg.max_lines:
            stop = "line budget"
            break
        s = yield ctx.set(gain=K)
        g = states.growth(s, ref) or 1.0
        hf_up = (s.get("hf_frac") or 0) - (ref.get("hf_frac") or 0)
        l1d = (ref.get("lag1") or 0) - (s.get("lag1") or 0)
        ring = (s.get("ring") or 0) / max(ref.get("ring") or 1e-9, 1e-9)
        force_bad = not _ok_force(s, cfg)
        rec = dict(gain=K, growth=g, hf_up=hf_up, lag1_drop=l1d, ring_up=ring, fmax=s.get("fmax"),
                   amp_err=s.get("amp_err"), a=s.get("a_demand"))
        if g >= cfg.sev_growth or ((s.get("fmax") or 0) > 3 * cfg.f_budget and g >= cfg.warn_growth):
            rec["verdict"] = "unstable (observed)"
            steps.append(rec)
            first_bad, stop = K, "instability observed"
            yield ctx.set(gain=0.7 * K_ok)              # settle below the last good gain
            break
        if g >= cfg.warn_growth or (hf_up >= cfg.hf_rise and l1d >= cfg.lag1_drop) or ring >= cfg.ring_rise:
            rec["verdict"] = "precursor"
            steps.append(rec)
            first_bad, stop = K, "precursor"
            break
        if force_bad:                              # gain-induced or topographic?  last good gain, then K again
            s2 = yield ctx.set(gain=K_ok)
            s3 = None
            if _ok_force(s2, cfg):
                s3 = yield ctx.set(gain=K)
            rec.update(recheck_fmax=s2.get("fmax"), repeat_fmax=(s3 or {}).get("fmax"))
            steps.append(rec)
            if s3 is not None and not _ok_force(s3, cfg):        # absent at K_ok, back at K
                rec["verdict"] = "force: gain (reproduced)"
                first_bad, stop = K, "force rises with gain"
                break
            if s3 is not None and (states.growth(s3, ref) or 1.0) >= cfg.warn_growth:
                rec["verdict"] = "precursor (on re-measure)"
                first_bad, stop = K, "precursor"
                break
            # force also at the lower gain (topographic), or not reproduced at K (sporadic): accept K
            rec["verdict"] = "force: topographic" if s3 is None else "force: sporadic (not reproduced)"
            K_ok = K
            acc.append(s3 if s3 is not None else s)
            topo_force += 1
            if topo_force >= 3:
                stop = "repeated topographic force"
                break
            continue
        rec["verdict"] = "ok"
        steps.append(rec)
        K_ok = K
        acc.append(s)
    K0 = max(cfg.margin * K_ok, 1.0)
    log(f"  C4init: gain ramp stops at {K_ok:.1f} ({stop}); ceiling {ceiling:.1f} (estimated); final gain {K0:.1f}")
    return K0, dict(gain_ok=K_ok, gain_first_bad=first_bad, ceiling_est=ceiling, stop=stop, steps=steps,
                    ref=states.reference(acc[-3:]), topo_force_events=topo_force)


def procedure(cfg: InitConfig | None = None, log=print):
    cfg = cfg or InitConfig()

    def proc(ctx):
        first, tried = yield from operating_point(ctx, cfg, log)
        n_op = len(ctx.lines)
        K0, info = yield from gain_ramp(ctx, cfg, first, log)
        return dict(A0=first["A0"], r=first["r"], gain=K0, op_lines=n_op, op_tried=[
            {k: t.get(k) for k in ("A0", "r", "gain", "fmax", "f99", "amp_err_rel", "tracking_loss_frac", "relief")}
            for t in tried], **info)
    return proc
