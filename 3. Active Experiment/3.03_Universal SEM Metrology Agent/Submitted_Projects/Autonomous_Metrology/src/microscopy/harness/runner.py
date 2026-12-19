"""Run one module on one case and turn it into a results row."""

from __future__ import annotations

import contextlib
import time
import traceback
from pathlib import Path

from microscopy import align, challenges, locate, measure, orchestrator, trace
from microscopy.harness import metrics, truth
from microscopy.harness.cases import Case
from microscopy.instrument import Instrument
from microscopy.instrument.fake import CHALLENGE_LOCKED, FakeInstrument

MODULES = ("align", "locate", "measure", "all")


def make_instrument(case: Case) -> Instrument:
    """Instrument in the challenge start state for this case."""
    start = challenges.snapshot()[case.challenge_id]["start"]["controls"]
    if case.source == "fake":
        return FakeInstrument.for_challenge(case.challenge_id, case.seed, scored=True)
    if case.source == "fixtures":
        inst = FakeInstrument.from_fixture(case.fixture, case.challenge_id, scored=True)
        inst.s.apply_start(start)
        return inst
    from microscopy.instrument import connect  # live sandbox: one at a time (connect closes the previous)

    inst = connect(specimen=case.specimen, seed=case.seed)
    challenges.apply_challenge_start(inst, case.challenge_id)
    return inst


def solve(module: str, inst: Instrument, case: Case, mode: str):
    b = challenges.briefing(case.challenge_id)
    if module == "align":
        return align.solve(inst, b)
    if module == "locate":
        truth.make_aligned(inst)  # isolate locate from align
        return locate.solve(inst, b)
    if module == "measure":
        truth.make_aligned(inst)
        if not truth.go_to_target(inst, case.challenge_id):  # isolate measure from locate
            raise RuntimeError("target position unknown for this case (no labels.json): can't isolate measure")
        return measure.solve(inst, b)
    if mode == "agent":
        from microscopy.orchestrator.agent import run_agent

        return run_agent(inst, b, dry_run=True)
    return orchestrator.run(inst, b, dry_run=True)


def run_case(case: Case, module: str, out_dir: Path, mode: str = "scripted", images: bool = False) -> dict:
    row: dict = {"case": case.name, "challenge_id": case.challenge_id, "specimen": case.specimen, "seed": case.seed,
                 "source": case.source, "module": module, "mode": mode, "error": None}
    t0 = time.monotonic()
    inst = None
    with trace.run(out_dir / "cases" / case.name / module, save_images=images):
        try:
            inst = make_instrument(case)
            inst.ledger = type(inst.ledger)(sink=inst.ledger.sink)  # cost counts from the challenge start
            inst.blocked_actions = set(CHALLENGE_LOCKED)
            res = solve(module, inst, case, mode)
            inst.blocked_actions = set()
            live = case.source == "live"
            row.update(answer=res.answer, confidence=res.confidence, why=res.why, **metrics.cost(inst, live))
            t_s = row["t_s"]
            tgt = truth.target(inst, case.challenge_id)
            if module == "align":
                row.update(metrics.align_metrics(inst, truth.column_errors(inst)))
            elif module == "locate":
                row.update(metrics.locate_metrics(res.answer, tgt))
            else:
                row.update(metrics.measure_metrics(case.challenge_id, res.answer, tgt, t_s, row["touch_alarms"]))
                if module == "all":
                    loc = res.debug.get("stages", {}).get("locate", {}).get("answer", {})
                    row.update(metrics.locate_metrics(loc, tgt))
        except Exception as e:  # noqa: BLE001 - one bad case must not stop the benchmark
            row["error"] = f"{type(e).__name__}: {e}"
            row["traceback"] = traceback.format_exc(limit=4)
        finally:
            if inst is not None:
                with contextlib.suppress(Exception):
                    inst.s.close()
    row["harness_s"] = round(time.monotonic() - t0, 2)
    return row
