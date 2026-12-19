"""One entry point for the Challenge-3 algorithms.

    run(twin, algo="A"|"B"|"C"|"D", scan=None, score_channels=False)

A   challenges.fastest_attractive, unchanged.
B   physics boundary search (algo_b), constant-rate final frame under the supervisor.
C   B's window/gain + GP rate search (algo_c), constant-rate final frame under the supervisor.
D   B's tuning + adaptive (variable line rate) supervisor in the final frame.
B3  B with the fixes from its benchmark (algo_b3): energy-scaled amplitudes, boundary step-back,
    no re-measure in the gain stage, relative force limits when 2 nN is infeasible.

Every result carries the same time accounting:
  sim  : instrument time = sum of 1/rate over every line scanned (tuning + final);
         the twin's frame time convention is lines / scan_rate
  wall : prepare (auto-tune + phase centring), tuning, final image, total
and the same coverage/force/fidelity features (features.image_features).  The scan
size, points, lines, angle and channels of the presented scan are never changed.

``score_channels`` asks for Truth/NormMean in the final image for offline scoring only.
"""
from __future__ import annotations

import time

from afmac import challenges as ch, core
from afmac.c3x import algo_b, algo_b3, algo_c, drive, features
from afmac.c3x.guard import Supervisor

NM = 1e-9
KEEP = ("scan_size", "points", "lines", "scan_angle")


def accounting(res, tuning_lines, prepare_wall, tuning_wall):
    final = res["lines"]
    sc = res["scan"]
    final_sim = sum(1.0 / ((d.get("applied") or {}).get("scan_rate") or sc["scan_rate"]) for d in final)
    tune_sim = sum(1.0 / s["rate"] for s in tuning_lines)
    n = len(final)
    return dict(final_lines=n, frame_sim_s=final_sim, effective_rate=n / final_sim if final_sim else None,
                tuning_line_count=len(tuning_lines), tuning_sim_s=tune_sim, total_sim_s=tune_sim + final_sim,
                prepare_wall_s=prepare_wall, tuning_wall_s=tuning_wall, final_wall_s=res["seconds"])


def _run_a(twin, scan, log):
    t0 = time.time()
    res = ch.fastest_attractive(twin, scan=scan, log=log)
    T = res["tuning_lines"]
    tune_wall = sum(x["seconds"] for x in res.get("tuning_runs", []))
    acc = accounting(res, T, getattr(res.get("instrument"), "seconds", 0.0), tune_wall)
    ch_ = res["choice"]
    res.update(algorithm="A", time=dict(acc, total_wall_s=time.time() - t0),
               image=features.image_features(res["lines"], ch_["A0"], ch_["A0"] * ch_["r"]))
    return res


def run(twin, algo: str = "B", scan: dict | None = None, score_channels: bool = False, cfg=None, log=print) -> dict:
    t0 = time.time()
    algo = algo.upper()
    scan = ch._present_scan(twin, scan)
    if algo == "A":
        return _run_a(twin, scan, log)
    inst = core.prepare_ac(twin, log=log)
    t_prep = time.time() - t0
    ctx = drive.Ctx(inst, scan, log)
    if algo in ("B", "D"):
        cfg = cfg or algo_b.Config()
        proc = algo_b.procedure(cfg, log)
    elif algo == "B3":
        cfg = cfg or algo_b3.Config()
        proc = algo_b3.procedure(cfg, log)
    elif algo == "C":
        cfg = cfg or algo_c.Config()
        proc = algo_c.procedure(cfg, log)
    else:
        raise ValueError(f"unknown algorithm {algo!r}")
    t1 = time.time()
    choice, runs = drive.run_procedure(twin, ctx, proc, log=log)
    t_tune = time.time() - t1
    ref = next((s for s in reversed(ctx.lines) if abs(s["rate"] - scan["scan_rate"]) < 1e-9
                and abs(s["gain"] - choice["gain"]) < 1e-9 and abs(s["A0"] - choice["A0"]) < 1e-15), ctx.lines[-1])
    tr_limit = max(cfg.tr_factor * ref["tr_rt"], ref["tr_rt"] + cfg.tr_add)
    cap = 0.95 * choice["first_bad"] if choice.get("first_bad") else 10.0
    log(f"C3{algo} choice: A0 {choice['A0']/NM:.1f} nm r {choice['r']:.2f} gain {choice['gain']:.1f} "
        f"rate {choice['rate']:.2f} Hz after {len(ctx.lines)} tuning lines")
    sup = Supervisor(inst, choice["A0"], choice["r"], choice["gain"], choice["rate"], ref, tr_limit,
                     adaptive=(algo == "D"), rate_floor=scan["scan_rate"], rate_cap=cap,
                     f99_max=choice.get("f99_max", cfg.f99_max), spike_max=choice.get("fmax_max", cfg.fmax_max))
    chans = core.SCORE_CHANNELS if score_channels else core.CONTROL_CHANNELS
    final_scan = {**scan, "scan_rate": choice["rate"]}
    assert all(final_scan[k] == scan[k] for k in KEEP)
    res = core.run_held(twin, final_scan, sup, channels=chans, log=log)
    res["instrument"] = inst
    acc = accounting(res, ctx.lines, t_prep, t_tune)
    res.update(challenge="fastest_attractive", algorithm=algo, choice=choice, final_rate=choice["rate"],
               tuning_runs=runs, tuning_lines=ctx.lines, config=vars(cfg), tr_limit=tr_limit,
               time=dict(acc, total_wall_s=time.time() - t0),
               image=features.image_features(res["lines"], choice["A0"], choice["A0"] * choice["r"]),
               total_seconds=time.time() - t0)
    return res
