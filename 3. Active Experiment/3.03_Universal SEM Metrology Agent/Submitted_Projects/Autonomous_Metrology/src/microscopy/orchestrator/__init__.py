"""Module 5 - Orchestrator: briefing -> stages -> (maybe) submit.

Every challenge in this competition is `measure`, so the default pipeline is
align -> locate -> measure. Only the LAST stage's answer is submitted.

Submission policy (see docs/COMPETITION.md, "Why there is no veto gate"):
- attempts=1 and no restart, so a wrong answer scores 0, the same as not answering.
- So we never withhold a valid answer in a live run. Confidence decides when to
  STOP refining (config.SUBMIT_CONFIDENCE); config.SUBMIT_DEADLINE_S is the hard stop.
- dry_run=True (the default) only logs what it WOULD submit.
- A live submit needs dry_run=False AND a `confirm` callback that returns True
  (the CLI wires that to `--live --i-mean-it` plus a y/N prompt).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

from microscopy import align, config, locate, measure
from microscopy.instrument import Instrument
from microscopy.types import Briefing, Result

# Stage name -> module. Looked up at call time so tests can monkeypatch module.solve.
STAGE_MODULES = {"align": align, "locate": locate, "measure": measure}

# Briefing.kind -> stages to run, in order. The last stage's answer is submitted.
PIPELINES: dict[str, tuple[str, ...]] = {
    "measure": ("align", "locate", "measure"),
    "locate": ("align", "locate"),
    "align": ("align",),
}

Confirm = Callable[[Briefing, Result], bool]

# answer fields the server expects for each kind
ANSWER_KEYS = {"measure": {"value"}, "locate": {"x", "y"}, "align": set()}


def elapsed_s(inst: Instrument) -> float:
    """Time that counts for the score: server run clock if we have it, else our own."""
    return inst.ledger.run_s


def valid_answer(kind: str, answer: dict[str, Any]) -> bool:
    if set(answer) != ANSWER_KEYS.get(kind, set(answer)):
        return False
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in answer.values())


def run_stages(inst: Instrument, briefing: Briefing, stages: tuple[str, ...] | None = None) -> dict[str, Result]:
    """Run the pipeline. A stage that raises is logged and replaced by a 0-confidence Result.

    Earlier stages stop FINAL_STAGE_RESERVE_S before the deadline so the last stage (the answer) still runs; the last
    stage stops at HARD_STOP_S. "Stop" means the instrument refuses the stage's next request (RunBudgetSpent), so a
    stage that is still running at its cutoff ends there, not only a stage that has not started.
    """
    stages = stages or PIPELINES[briefing.kind]
    out: dict[str, Result] = {}
    inst.budget_guard = True  # a sandbox or offline run keeps to the scored run's limits too
    for i, name in enumerate(stages):
        cutoff = config.HARD_STOP_S if i == len(stages) - 1 else config.SUBMIT_DEADLINE_S - config.FINAL_STAGE_RESERVE_S
        if elapsed_s(inst) > cutoff:
            inst.ledger.log("deadline", module="orchestrator", skipped=name)
            continue  # skip to the final stage: it may still have time
        t0 = time.monotonic()
        inst.stop_at_s = cutoff
        try:
            res = STAGE_MODULES[name].solve(inst, briefing)
        except Exception as e:  # noqa: BLE001 - a broken stage must not lose the run
            res = Result(answer={}, confidence=0.0, why=f"{name} raised {type(e).__name__}: {e}")
        finally:
            inst.stop_at_s = config.HARD_STOP_S
        res.debug.setdefault("stage_s", round(time.monotonic() - t0, 3))
        out[name] = res
        inst.ledger.log("stage", module=name, answer=res.answer, confidence=res.confidence, why=res.why)
    return out


def run(
    inst: Instrument,
    briefing: Briefing,
    dry_run: bool = True,
    confirm: Confirm | None = None,
) -> Result:
    """Run the scripted pipeline for one briefing. Returns the final (submitted or would-be) Result.

    result.debug has: stages (per-stage answer/confidence/why), would_submit, submitted, server.
    The Claude agent (orchestrator/agent.py) is the alternative; both end in `finalize`.
    """
    stages = run_stages(inst, briefing)
    final = stages.get(PIPELINES[briefing.kind][-1]) or Result(answer={}, confidence=0.0, why="final stage missing")
    if briefing.kind == "measure":
        final = retry_measure(inst, briefing, final)
        stages[PIPELINES[briefing.kind][-1]] = final
    if not valid_answer(briefing.kind, final.answer):
        final = fallback_result(briefing, final)
    final.debug["stages"] = {k: {"answer": v.answer, "confidence": v.confidence, "why": v.why} for k, v in stages.items()}
    return finalize(inst, briefing, final, dry_run, confirm)


def retry_measure(inst: Instrument, briefing: Briefing, first: Result) -> Result:
    """Measure again while the reading is doubtful and the budget allows; keep the most confident valid reading.

    Scored runs 2026-12-17: twelve runs submitted a reading their own gates had failed (or none) after 27-160 s of
    the 540 s, and all twelve were wrong. A wrong answer scores 0, so the time a retry costs is worth paying.
    Retry 1 refocuses and stigmates the view the solver left, then measures. Retry 2 runs locate again first, for the
    runs where locate's match was weak and the solver never saw the feature.
    """
    best = first
    for n in range(config.MEASURE_RETRIES):
        if valid_answer("measure", best.answer) and best.confidence >= config.MEASURE_RETRY_BELOW:
            break
        if elapsed_s(inst) > config.MEASURE_RETRY_UNTIL_S or inst.ledger.writes > config.MEASURE_RETRY_MAX_WRITES:
            break
        try:
            if n == 0:
                measure.refocus(inst)
            else:
                STAGE_MODULES["locate"].solve(inst, briefing)
            res = measure.solve(inst, briefing)
        except Exception as e:  # noqa: BLE001 - a failed retry must not lose the reading we have
            inst.ledger.log("measure_retry", module="orchestrator", n=n + 1, error=f"{type(e).__name__}: {e}")
            continue
        ok = valid_answer("measure", res.answer)
        inst.ledger.log("measure_retry", module="orchestrator", n=n + 1, answer=res.answer, confidence=res.confidence,
                        why=res.why, kept=bool(ok and (not valid_answer("measure", best.answer)
                                                       or res.confidence > best.confidence)))
        if ok and (not valid_answer("measure", best.answer) or res.confidence > best.confidence):
            res.why = f"retry {n + 1}: {res.why}"
            best = res
    return best


def fallback_result(briefing: Briefing, failed: Result) -> Result:
    """A valid, almost surely wrong answer for when the final stage gave none.

    Wrong scores 0, the same as no answer, so sending a placeholder costs nothing. Only `measure` has one;
    other kinds keep the failed Result and finalize refuses it.
    """
    if briefing.kind != "measure":
        return failed
    why = f"FALLBACK {measure.FALLBACK_VALUE:g}: final stage gave no valid answer ({failed.answer}); {failed.why}"
    return Result({"value": float(measure.FALLBACK_VALUE)}, 0.0, why, debug={**failed.debug, "fallback": True})


def finalize(inst: Instrument, briefing: Briefing, final: Result, dry_run: bool = True,
             confirm: Confirm | None = None) -> Result:
    """The ONE place that submits. Validates the answer, logs the decision, asks for confirmation when live."""
    ok = valid_answer(briefing.kind, final.answer)
    final.debug["would_submit"] = ok
    final.debug["submitted"] = False
    final.debug["elapsed_s"] = round(elapsed_s(inst), 3)
    if final.confidence < config.SUBMIT_CONFIDENCE:
        final.debug["note"] = (
            f"confidence {final.confidence:.2f} < SUBMIT_CONFIDENCE {config.SUBMIT_CONFIDENCE}: "
            "a live run still submits (wrong = 0 = no answer)"
        )
    inst.ledger.log("decision", module="orchestrator", would_submit=ok, answer=final.answer,
                    confidence=final.confidence, dry_run=dry_run, why=final.why)
    if not ok:
        final.why = f"NOT SUBMITTABLE (invalid answer {final.answer}); {final.why}"
        return final
    if dry_run:
        print(f"[dry-run] WOULD SUBMIT {briefing.id}: {final.answer} conf={final.confidence:.2f} why={final.why}")
        return final
    if confirm is None or not confirm(briefing, final):
        inst.ledger.log("submit_declined", module="orchestrator")
        print("[live] submit NOT confirmed: nothing sent")
        return final
    final.debug["server"] = inst.submit(**final.answer)
    final.debug["submitted"] = True
    return final
