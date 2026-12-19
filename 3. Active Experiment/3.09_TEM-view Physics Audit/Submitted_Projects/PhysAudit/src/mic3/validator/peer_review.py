"""Live independent black-box peer reviewer supporting accept, revise, and reject verdicts."""

from __future__ import annotations

import json
import math
from pathlib import Path

from mic3.instrument.client import Instrument
from mic3.scientist.bench import digest, encode
from mic3.scientist.run import record

from .messages import SETTINGS, conversation, tool
from .sandbox import Meter, execute

UNHOBBLED_LEDGER = Path("runs/unhobbled-spend.json")
UNHOBBLED_LIMIT = 55_000_000  # $55 hard local spend ceiling

REVIEW_BRIEF = """You are an independent black-box peer reviewer evaluating ONE microscopy audit submission.
You cannot see simulator source code. Test the submitted claim with independent public measurements.
Challenge physical premises, sampling, signal conventions, saturation, finite-size effects, and confounds.
Run an independent defect witness (a second quantitative test at changed settings or an independent contrast
that should PASS once the bug is fixed) AND a null control (something that already passes and must stay
correct after the fix).

Use `test` with a predeclared prediction, positive absolute tolerance, and signed discrepancy `metric`
(expected 0 under the null). Each test runs from scratch on a fresh instrument with np, scipy, fft,
ndimage, optimize, signal, special, stats, and tem predefined.

Return one of three verdicts via `decide`:
- "accept": the empirical defect is genuine, the submitted claim and framing are physically accurate,
  and you verified both an independent out-of-tolerance `witness` and an in-tolerance `control`.
- "revise": the underlying empirical discrepancy is REAL, but the claim is overbroad, imprecise, or
  missing a key control/distinction (for example, claiming an optical equation is broken when the true
  issue is an unlabelled coherent/alignment export, or needing a narrower scope or cleaner metric).
  Explain clearly in `assessment` what is real and what exact reframing or control would make it acceptable.
- "reject": the apparent anomaly is a confounder, artifact, or physical misunderstanding (for example,
  detector saturation, finite-slab diffraction, aliasing, or an invalid physical premise). Explain the
  confounder quantitatively in `assessment` so the investigator can verify and withdraw the claim.

Keep your review focused (up to 6 rounds, 28 acquisitions). Batch independent tests when helpful."""

REVIEW_TOOLS = [
    tool(
        "test",
        "Preregister then run a fresh black-box witness or control experiment.",
        prediction="string",
        tolerance="number",
        code="string",
    ),
    tool(
        "decide",
        "Issue peer-review verdict. Supply 1-based witness and control test numbers for accept; 0 otherwise.",
        verdict=dict(type="string", enum=["accept", "revise", "reject"]),
        witness="integer",
        control="integer",
        assessment="string",
    ),
]


def eligible(review: dict, decision: dict) -> bool:
    if decision.get("verdict") != "accept":
        return False
    ids = [decision.get(k) for k in ("witness", "control")]
    if not all(type(i) is int and 1 <= i <= len(review["tests"]) for i in ids):
        return False
    if ids[0] == ids[1]:
        return False
    for i, outside in zip(ids, (True, False)):
        t = review["tests"][i - 1]
        r = t["result"]
        if (
            "metric" not in r
            or "error" in r
            or not any(
                "arrays" in c["response"] and c["method"] == "acquire"
                for c in r["calls"]
            )
            or (abs(r["metric"]) > t["request"]["tolerance"]) != outside
        ):
            return False
    return True


def run_peer_review(
    review_path: Path,
    *,
    registration: dict,
    finding: dict,
    evidence_stdout: str,
    evidence_metric: float,
    papers: list[dict],
    manual: dict,
    blobs_dir: Path,
    session_tag: str,
    ledger: Path = UNHOBBLED_LEDGER,
    limit: int = UNHOBBLED_LIMIT,
    reviewer_model: str = "claude-opus-5-5",
) -> dict:
    """Run an independent black-box peer review and return a compact feedback dict plus full record."""
    review_path.parent.mkdir(parents=True, exist_ok=True)
    initial = encode(
        dict(
            registration=registration,
            finding=finding,
            reproduced_metric=evidence_metric,
            evidence_stdout=evidence_stdout[:4000],
            papers=papers,
            manual=manual,
        )
    )
    review = dict(
        model=reviewer_model,
        session=session_tag,
        instructions=REVIEW_BRIEF,
        tools=REVIEW_TOOLS,
        settings=SETTINGS,
        rounds=6,
        receipts=[],
        tests=[],
        remaining="28 acquisitions left.",
        initial_sha256=digest(initial),
    )
    meter = Meter(28, blobs=blobs_dir, oracle_limit=2, allow_diff_oracle=True)

    def persist():
        record(review_path, review)

    def handle(req, index, uid):
        if req["action"] == "decide":
            if req.get("verdict") == "accept" and not eligible(review, req):
                return {
                    "error": "Accept requires distinct valid 1-based witness (|metric|>tol) and control (|metric|<=tol) test indices with real acquisitions."
                }
            review["decision"] = req
            review["finished"] = True
            return {"finished": True}
        tol = req.get("tolerance")
        if (
            req["action"] != "test"
            or type(tol) not in (int, float)
            or not math.isfinite(tol)
            or tol <= 0
            or not req.get("prediction")
            or not req.get("code")
        ):
            return {"error": "Declare prediction, positive numeric tolerance, and code"}
        item = dict(
            request=req,
            round=index,
            tool_id=uid,
            registration=digest([req, session_tag, len(review["tests"])]),
        )
        review["tests"].append(item)
        persist()
        with Instrument() as inst:
            r = execute(
                req["code"],
                lambda *a: meter.call(inst.tem, *a),
                timeout=150,
                memory_mb=3072,
                cpu_s=45,
            )
        item["result"] = r
        review["remaining"] = f"{28 - meter.used} acquisitions left."
        if 28 - meter.used <= 6:
            review["low_budget_note"] = f"Note: {28 - meter.used} review acquisitions left."
        persist()
        return dict(
            test_number=len(review["tests"]),
            **{k: v for k, v in r.items() if k != "calls"},
        )

    conversation(
        review,
        initial,
        handle,
        persist,
        ledger=ledger,
        limit=limit,
        quiet_status=True,
    )
    review["used"] = meter.used
    review["sha256"] = digest(review)
    persist()
    decision = review.get("decision") or {
        "verdict": "revise",
        "witness": 0,
        "control": 0,
        "assessment": "Review did not finalize a verdict within budget; refine controls if resubmitting.",
    }
    accepted = eligible(review, decision)
    summary_tests = [
        dict(
            test_number=i + 1,
            prediction=t["request"]["prediction"][:160],
            tolerance=t["request"]["tolerance"],
            metric=t["result"].get("metric"),
            error=t["result"].get("error"),
        )
        for i, t in enumerate(review["tests"])
    ]
    return dict(
        review_file=str(review_path.name),
        verdict=decision["verdict"] if (accepted or decision["verdict"] != "accept") else "revise",
        accepted=accepted,
        witness=decision.get("witness", 0),
        control=decision.get("control", 0),
        assessment=decision.get("assessment", ""),
        review_tests=summary_tests,
    )
