"""C4 orchestration.

run(twin, algo)            unknown-sample entry: prepare (auto-tune, phase), shared initial
                           tuning (init.py), one final frame with controller B, C, D or fixed.
run_matched(twin, finals)  benchmark: ONE preparation and initial tuning, then several final
                           frames from identical starting settings (randomized order), so
                           fixed-vs-adaptive differences are not confounded with tuning:
                             opfix30  init's A0 and r, gain fixed at the twin default 30 (Exp. 2)
                             fixed    init's A0, r and gain, held (Exp. 3)
                             B, C, D  the same start, adaptive (Exp. 4-6)
                             *_low    the same controller started at 0.3 x the tuned gain
                             *_rate   the same controller with a benchmark disturbance: the scan
                                      rate doubles from line 12 (labelled; not part of a controller)
run_a(twin)                challenges.self_tuning_feedback, unchanged (Algorithm A).

The scan size, points, lines and angle of the presented scan are never changed.
``score_channels`` adds Truth/NormMean to the final frames for offline scoring only.
"""
from __future__ import annotations

import random
import time

from afmac import challenges as ch, core
from afmac.c4x import control, drive, init, states

NM = 1e-9
KEEP = ("scan_size", "points", "lines", "scan_angle")


def _final_scan(scan, rate=None):
    out = {**scan, "scan_rate": rate or scan["scan_rate"]}
    assert all(out[k] == scan[k] for k in KEEP)
    return out


def tune(twin, scan, cfg=None, log=print):
    t0 = time.time()
    inst = core.prepare_ac(twin, log=log)
    t_prep = time.time() - t0
    cfg = cfg or init.InitConfig()
    ctx = drive.Ctx(inst, scan, log)
    t1 = time.time()
    choice, runs = drive.run_procedure(twin, ctx, init.procedure(cfg, log), log=log)
    seed = [s for s in ctx.lines if abs(s["A0"] - choice["A0"]) < 1e-15 and abs(s["r"] - choice["r"]) < 1e-9]
    timing = dict(prepare_wall_s=t_prep, tuning_wall_s=time.time() - t1, tuning_lines=len(ctx.lines),
                  tuning_sim_s=sum(s["sim_seconds"] for s in ctx.lines),
                  tuning_fmax_nN=max((s.get("fmax") or 0) for s in ctx.lines) / 1e-9)
    log(f"C4 init: A0 {choice['A0']/NM:.1f} nm r {choice['r']:.2f} gain {choice['gain']:.1f} "
        f"after {len(ctx.lines)} lines ({choice['stop']})")
    return inst, choice, ctx, seed, runs, timing, cfg


def make(variant, inst, choice, scan, seed, cfg):
    base = variant.split("_")[0]
    gain = choice["gain"]
    if variant.endswith("_low"):
        gain = 0.3 * choice["gain"]
    if base == "opfix30":
        gain, base = 30.0, "fixed"
    kw = dict(ref=choice.get("ref"), gain_ok=choice.get("gain_ok"), cfg=states.StateConfig(f_budget=cfg.f_budget))
    cls = control.CONTROLLERS[base]
    if base in ("C", "D", "D2"):
        kw["seed_lines"] = seed
    ctl = cls(inst, choice["A0"], choice["r"], gain, scan["scan_rate"], **kw)
    ctl.K0 = choice["gain"]                  # the tuned value, also for *_low starts
    if variant.endswith("_rate"):
        ctl = control.Disturb(ctl, at=12, rate_factor=2.0)
    return ctl


def final_frame(twin, variant, inst, choice, scan, seed, cfg, channels, log=print):
    ctl = make(variant, inst, choice, scan, seed, cfg)
    t0 = time.time()
    res = core.run_held(twin, _final_scan(scan), ctl, channels=channels, log=log)
    sim = sum(1.0 / ((d.get("applied") or {}).get("scan_rate") or scan["scan_rate"]) for d in res["lines"])
    res.update(variant=variant, final_wall_s=time.time() - t0, frame_sim_s=sim)
    return res


def run_matched(twin, finals, scan=None, score_channels=True, order_seed=0, log=print):
    t0 = time.time()
    scan = ch._present_scan(twin, scan)
    inst, choice, ctx, seed, runs, timing, cfg = tune(twin, scan, log=log)
    order = list(finals)
    random.Random(order_seed).shuffle(order)
    chans = core.SCORE_CHANNELS if score_channels else core.CONTROL_CHANNELS
    out = {}
    for v in order:
        log(f"  final frame: {v}")
        out[v] = final_frame(twin, v, inst, choice, scan, seed, cfg, chans, log)
    return dict(challenge="self_tuning_feedback", kind="matched", instrument=inst, choice=choice,
                tuning_lines=ctx.lines, tuning_runs=runs, timing=timing, order=order, finals=out,
                init_config=vars(cfg), total_wall_s=time.time() - t0)


def run(twin, algo="B", scan=None, score_channels=False, log=print):
    algo = algo.upper() if algo.lower() != "fixed" else "fixed"
    if algo == "A":
        return run_a(twin, scan, log)
    t0 = time.time()
    scan = ch._present_scan(twin, scan)
    inst, choice, ctx, seed, runs, timing, cfg = tune(twin, scan, log=log)
    chans = core.SCORE_CHANNELS if score_channels else core.CONTROL_CHANNELS
    res = final_frame(twin, algo, inst, choice, scan, seed, cfg, chans, log)
    res.update(challenge="self_tuning_feedback", algorithm=algo, instrument=inst, choice=choice,
               tuning_lines=ctx.lines, tuning_runs=runs, timing=timing, total_wall_s=time.time() - t0)
    return res


def run_a(twin, scan=None, log=print):
    t0 = time.time()
    res = ch.self_tuning_feedback(twin, scan=scan, log=log)
    res.update(algorithm="A", total_wall_s=time.time() - t0)
    return res
