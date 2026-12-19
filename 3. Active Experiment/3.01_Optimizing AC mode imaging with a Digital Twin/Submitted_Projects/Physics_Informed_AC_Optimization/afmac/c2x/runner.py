"""One entry point for the Challenge-2 algorithms.

    run(twin, algo="A"|"B"|"C", scan=None, score_channels=False)

* A calls ``challenges.lowest_force_repulsive`` unchanged; its final image is then scored
  with the same coverage function as B and C.
* B and C: phase-centred tune (``core.prepare_ac``), tuning procedure, then a verification
  pass of 8 lines spread over the whole frame (aspect 1:1) at the chosen settings, which
  checks other slow-axis positions of a heterogeneous sample.  If it shows persistent
  marginal/switching readings, the next stable candidate with more margin is verified
  (at most twice).  Then the final image under the operator guard.
* If no stable repulsive candidate was found, the final image is still taken at the most
  repulsive measured setting and the result says ``achieved=False``: the report must
  state that stable low-force repulsive imaging was not achieved there.

``score_channels`` asks the twin for Truth/NormMean in the final image for the offline
evaluation only; no decision reads them.
"""
from __future__ import annotations

import time

from afmac import challenges as ch, core, engine
from afmac.c2x import algo_b, algo_c, drive, features
from afmac.c2x.guard import OperatorGuard

NM = 1e-9
VERIFY_LINES = 8


def _verify(twin, inst, scan, c, log, osc_rule="lag1"):
    c = {**c, "r": min(c["r"], drive.r_max(inst, c["A0"]))}
    settings = {**inst.scan_for(c["A0"], c["r"]), "gain": c["gain"], "scan_rate": c.get("rate") or scan["scan_rate"]}
    res = core.run_held(twin, {**scan, "lines": VERIFY_LINES, "aspect": "1:1"}, core.Fixed(settings),
                        channels=core.CONTROL_CHANNELS, log=log)
    out = []
    for i, d in enumerate(res["lines"]):
        f = features.line_features(d, A0=c["A0"], A_sp=c["r"] * c["A0"])
        cl = features.classify_pixels(d, f, changed=False, run_start=(i == 0), A0=c["A0"], A_sp=c["r"] * c["A0"],
                                      osc_rule=osc_rule)
        out.append(dict(nonrep=f["nonrep"], margin=f["margin"], margin_inner=f["margin_inner"], fmax=f["fmax"],
                        f99=f["f99"], classes=cl))
    bad = [x for x in out if x["classes"]["marginal"] + x["classes"]["switching"] + x["classes"]["tracking_loss"] > 0
           or x["margin_inner"] < 1.0]
    return dict(run=res["run"], seconds=res["seconds"], lines=out, ok=not bad, bad_lines=len(bad),
                fmax=max(x["fmax"] for x in out), A0=c["A0"], r=c["r"], gain=c["gain"])


def _safer(choice, cfg, tried):
    """The next stable candidate with at least 2 deg more margin, lowest force first."""
    ok = [c for c in algo_b.select(choice.get("candidates", []), cfg)
          if c["margin"] >= choice.get("margin_tuning", 0) + 2.0 and (c["A0"], c["r"]) not in tried]
    return min(ok, key=lambda c: c["fmax"]) if ok else None


def run(twin, algo: str = "B", scan: dict | None = None, score_channels: bool = False, cfg=None, log=print,
        verify: bool = True) -> dict:
    t0 = time.time()
    algo = algo.upper()
    if algo == "A":
        res = ch.lowest_force_repulsive(twin, scan=scan, log=log)
        res.update(algorithm="A", coverage=features.coverage(res["lines"], res.get("instrument")),
                   tuning_line_count=len(res["tuning_lines"]))
        return res

    scan = ch._present_scan(twin, scan)
    inst = core.prepare_ac(twin, log=log)
    ctx = drive.Ctx(inst, scan, log)
    if algo == "B":
        cfg = cfg or algo_b.Config()
        proc = algo_b.procedure(cfg, log)
    elif algo == "B2":                       # B with the "growth" oscillation rule (after the flat-sample finding)
        cfg = cfg or algo_b.Config(osc_rule="growth")
        proc = algo_b.procedure(cfg, log)
    elif algo == "C":
        cfg = cfg or algo_c.Config()
        proc = algo_c.procedure(cfg, log)
    else:
        raise ValueError(f"unknown algorithm {algo!r}")
    ctx.osc_rule = getattr(cfg, "osc_rule", "lag1")
    choice, runs = drive.run_procedure(twin, ctx, proc, log=log)
    achieved = bool(choice.get("feasible"))
    if not achieved:
        fb = algo_b.fallback_choice(choice.get("candidates", []), cfg)
        if fb is not None:
            choice.update(A0=fb["A0"], r=fb["r"], gain=fb["gain"])
        log(f"C2{algo}: no stable repulsive candidate ({choice.get('reason')}); imaging at the most repulsive "
            f"measured setting")
    log(f"C2{algo} choice: A0 {choice['A0']/NM:.1f} nm r {choice['r']:.3f} gain {choice['gain']:.1f} "
        f"after {len(ctx.lines)} tuning lines (settled peak {choice.get('fmax_tuning', float('nan'))/1e-9:.1f} nN)")
    verification, tried = [], {(choice["A0"], choice["r"])}
    if achieved and verify:
        for _ in range(2):
            v = _verify(twin, inst, scan, {**choice, "rate": scan["scan_rate"]}, log, ctx.osc_rule)
            verification.append({k: v[k] for k in v if k != "lines"} | {"lines": v["lines"]})
            log(f"  verify A0 {choice['A0']/NM:.1f} nm r {choice['r']:.3f}: "
                f"{'ok' if v['ok'] else f'{v['bad_lines']} lines with persistent violations'}")
            if v["ok"]:
                break
            nxt = _safer(choice, cfg, tried)
            if nxt is None:
                break
            tried.add((nxt["A0"], nxt["r"]))
            choice.update(A0=nxt["A0"], r=nxt["r"], fmax_tuning=nxt["fmax"], margin_tuning=nxt["margin"],
                          switched_after_verify=True)
    g = OperatorGuard(inst, choice["A0"], choice["r"], choice["gain"], scan["scan_rate"],
                      r_safe=choice.get("r_safe"), m_req=cfg.m_req, osc_rule=ctx.osc_rule)
    chans = core.SCORE_CHANNELS if score_channels else core.CONTROL_CHANNELS
    res = core.run_held(twin, dict(scan), g, channels=chans, log=log)
    res["instrument"] = inst
    res.update(challenge="lowest_force_repulsive", algorithm=algo, achieved=achieved, choice=choice,
               tuning_runs=runs, tuning_lines=ctx.lines, tuning_line_count=len(ctx.lines),
               verification=verification, verify_lines=sum(len(v["lines"]) for v in verification),
               config=vars(cfg), coverage=features.coverage(res["lines"], inst), total_seconds=time.time() - t0)
    return res
