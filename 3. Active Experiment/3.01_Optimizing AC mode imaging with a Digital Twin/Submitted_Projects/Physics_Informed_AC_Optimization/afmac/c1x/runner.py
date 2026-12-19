"""One entry point for the three Challenge-1 algorithms.

    run(twin, f_max, algo="A"|"B"|"C", scan=None, score_channels=False)

* A calls ``challenges.best_image_under_force`` unchanged; its tuning and final lines are
  then passed through the same force ledger so all three are reported identically.
* B and C tune with their own procedures (algo_b, algo_c) and take the final image with A's
  guard and thresholds (back off r by 0.05 when a line passes 0.75 F, relax below 0.4 F).
* No final image is taken when B or C find the cap infeasible: either the gentlest setting
  breaks it even at the slowest rate, or the final verification still fails after backing the
  setpoint off to 0.95. Imaging would repeat a setting not shown to stay under the cap. The
  result has ``declined=True`` and no lines. Before 2026-12-16 the runner imaged anyway
  (``image_when_infeasible=True`` restores that); the val v07 and blind b03 runs of B and C
  were taken that way (in the other 60 B/C runs the verification passed).

``score_channels`` asks the twin for Truth/NormMean in the final image, which only the
offline evaluation uses; by default only instrument channels are requested.
"""
from __future__ import annotations

import time

import numpy as np

from afmac import challenges as ch, core, engine
from afmac.c1x import algo_b, algo_c, drive, safety

NM, NN = 1e-9, 1e-9
FINAL_HI, FINAL_LO = 0.75, 0.4         # A's final-guard thresholds (fractions of the cap)


RATE_MIN = 0.1                          # the twin refuses scan rates below 100 mHz


class _Guard(ch.Guard):
    """A's final-image guard, unchanged, except that it never asks for a scan rate below the
    twin's minimum (A's guard slows by 0.7x while the rate is above 0.1 Hz, which can land
    below it)."""

    def settings(self):
        self.rate = max(self.rate, RATE_MIN)
        return super().settings()


def _final_lines_to_ledger(ledger, lines, inst):
    for d in lines:
        mf = np.concatenate([np.asarray(d["data"]["MaxForce"][k], float) for k in core.DIRS])
        ap = d.get("applied", {})
        A0 = (ap.get("drive_amp") or 0) * inst.m_per_drive_volt
        r = (d.get("setpoint") or 0) / A0 if A0 else float("nan")
        ledger.record("final", A0, r, float(ap.get("gain") or 0), float(ap.get("scan_rate") or 0),
                      float(np.nanmax(mf)))


def run(twin, f_max: float, algo: str = "B", scan: dict | None = None, score_channels: bool = False,
        cfg=None, log=print, image_when_infeasible: bool = False) -> dict:
    t0 = time.time()
    algo = algo.upper()
    ledger = safety.ForceLedger(f_max)
    if algo == "A":
        res = ch.best_image_under_force(twin, f_max, scan=scan, log=log)
        inst = res["instrument"]
        for s in res["tuning_lines"]:
            ledger.record("tuning", s["A0"], s["r"], s["gain"], s["rate"], s["fmax"])
        _final_lines_to_ledger(ledger, res["lines"], inst)
        res.update(algorithm="A", ledger=_ledger_report(ledger), tuning_line_count=len(res["tuning_lines"]))
        return res

    scan = ch._present_scan(twin, scan)
    inst = core.prepare_ac(twin, log=log)
    ctx = engine.Ctx(inst, scan, log)
    if algo == "B":
        cfg = cfg or algo_b.Config()
        proc = algo_b.procedure(cfg, ledger, log)
    elif algo == "C":
        cfg = cfg or algo_c.Config()
        proc = algo_c.procedure(cfg, ledger, log)
    else:
        raise ValueError(f"unknown algorithm {algo!r}")
    choice, runs = drive.run_procedure(twin, ctx, proc, ledger, log=log, max_images=4)
    log(f"C1{algo} choice: A0 {choice['A0']/NM:.1f} nm r {choice['r']:.3f} gain {choice['gain']:.1f} "
        f"rate {choice['rate']:.2f} Hz after {len(ctx.lines)} tuning lines "
        f"(tuning peak {ledger.summary('tuning').get('fmax_nN', 0):.2f} nN, cap {f_max/NN:g} nN)")

    infeasible = not choice.get("feasible", True) or choice.get("verified_final") is False
    if infeasible and not image_when_infeasible:
        if choice.get("feasible", True):
            choice["reason"] = "the final verification failed at the gentlest setpoint (r 0.95)"
        log(f"C1{algo}: no final image; {choice.get('reason', 'the cap is infeasible')} "
            f"(cap {f_max/NN:g} nN)")
        return dict(challenge="best_image_under_force", algorithm=algo, f_max=f_max, choice=choice,
                    declined=True, lines=[], instrument=inst, tuning_runs=runs, tuning_lines=ctx.lines,
                    tuning_line_count=len(ctx.lines), config=vars(cfg), ledger=_ledger_report(ledger),
                    total_seconds=time.time() - t0)

    def check(s):
        if s["fmax"] > FINAL_HI * f_max:
            return -1
        return 1 if s["fmax"] < FINAL_LO * f_max else 0

    choice["rate"] = max(choice["rate"], RATE_MIN)
    g = _Guard(inst, choice["A0"], choice["r"], choice["gain"], choice["rate"], check, relax="up",
                 slow_at_ceiling=True)
    chans = core.SCORE_CHANNELS if score_channels else core.CONTROL_CHANNELS
    res = core.run_held(twin, {**scan, "scan_rate": choice["rate"]}, g, channels=chans, log=log)
    res["instrument"] = inst
    _final_lines_to_ledger(ledger, res["lines"], inst)
    res.update(challenge="best_image_under_force", algorithm=algo, f_max=f_max, choice=choice,
               declined=False, tuning_runs=runs, tuning_lines=ctx.lines,
               tuning_line_count=len(ctx.lines), config=vars(cfg), ledger=_ledger_report(ledger),
               total_seconds=time.time() - t0)
    return res


def _ledger_report(ledger):
    return dict(cap_nN=ledger.cap / NN, final_margin_nN=ledger.margin() / NN,
                tuning=ledger.summary("tuning"), final=ledger.summary("final"),
                violations=[{k: v for k, v in x.items()} for x in ledger.violations],
                scatter=ledger.scatter)
