"""Fresh black-box scientific review, independent of domain, model and old findings."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mic3.instrument.client import Instrument
from mic3.scientist.bench import digest, encode
from mic3.scientist.run import record

from .gate import read_submission
from .messages import SETTINGS, conversation, tool
from .native import RULES
from .replay import verify
from .sandbox import Meter, execute

BRIEF = """Independently referee ONE microscopy claim using public black-box measurements.
You cannot see simulator code. Do not rely on the candidate's verdict. Challenge its physical
premises, sampling, signal conventions, settings, defaults, confounds, assumptions and effect size.
Test a physically independent contrast, at changed settings where possible. Seek a null control.
Distinguish a real wrong measurement from an unsupported attribution, legitimate hardware limit or
finite specimen. Use only supplied literature and analytical derivation. No invented references.
Use test with a predeclared quantitative prediction, a positive absolute tolerance and a signed
discrepancy metric (null zero). A defect witness should PASS once the defect is fixed. A null
control must already pass and remain correct after the fix. Each test is a separate fresh session.
Accept only if the submitted repro itself is diagnostic, you measured an independent out-of-tolerance
witness AND an in-tolerance control, and checked artifacts. Use decide with their 1-based test numbers.
Reject unsupported claims or abstain when uncertain. State limitations. No patch advice or source
requests. Up to 8 rounds and 32 acquisitions. Use multiple tests per round. Brief public reasons only.
""" + RULES[RULES.index("Each program") : RULES.index("Check for shared")]
TOOLS = [
    tool(
        "test",
        "Preregister then run a fresh black-box control or witness.",
        prediction="string",
        tolerance="number",
        code="string",
    ),
    tool(
        "decide",
        "Select the witness and control test numbers for acceptance. Use zeros otherwise.",
        verdict=dict(type="string", enum=["accept", "reject", "inconclusive"]),
        witness="integer",
        control="integer",
        assessment="string",
    ),
]


def eligible(review, decision):
    if decision.get("verdict") != "accept":
        return False
    ids = [decision.get(k) for k in ("witness", "control")]
    if not all(type(i) is int and 1 <= i <= len(review["tests"]) for i in ids):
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


def referee(path, number):
    run, t, reg = read_submission(path, number)
    target = path.parent / "reviews" / f"{path.stem}-{number}.json"
    target.parent.mkdir(exist_ok=True)
    target.touch(exist_ok=False)
    papers = [
        p
        for q in run["turns"][:number]
        for p in q["result"].get("papers", [])
        if p["id"] in [reg["citation_id"], *t["request"].get("citations", [])]
    ]
    initial = encode(
        dict(
            registration=reg,
            finding=t["request"],
            evidence=t["result"]["stdout"],
            papers=papers,
            manual=run["instrument"],
        )
    )
    review = dict(
        model="claude-opus-5-5",
        trace=path.name,
        turn=number,
        seal=run["sha256"],
        instructions=BRIEF,
        tools=TOOLS,
        settings=SETTINGS,
        rounds=8,
        receipts=[],
        tests=[],
        remaining="32 acquisitions left.",
        initial_sha256=digest(initial),
    )
    meter = Meter(32, blobs=path.parent / "arrays")

    def persist():
        record(target, review)

    def handle(req, index, uid):
        if req["action"] == "decide":
            if req.get("verdict") == "accept" and not eligible(review, req):
                return {"error": "Need valid witness and control indices"}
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
            return {"error": "Declare prediction, positive tolerance and code"}
        item = dict(
            request=req,
            round=index,
            tool_id=uid,
            registration=digest([req, review["seal"], len(review["tests"])]),
        )
        review["tests"].append(item)
        persist()
        with Instrument() as inst:
            r = execute(req["code"], lambda *a: meter.call(inst.tem, *a))
        item["result"] = r
        review["remaining"] = f"{32 - meter.used} acquisitions left."
        persist()
        return dict(
            test_number=len(review["tests"]),
            **{k: v for k, v in r.items() if k != "calls"},
        )

    conversation(review, initial, handle, persist)
    review["used"] = meter.used
    review["sha256"] = digest(review)
    persist()
    print(
        target.name, review.get("decision", {}).get("verdict", "incomplete"), flush=True
    )


def candidates(directory):
    for path in sorted(directory.glob("*.json")):
        if path.stem not in ("sonnet", "opus", "fable"):
            continue
        run = json.loads(path.read_text())
        if "sha256" not in run:
            continue
        verify(path)
        for n, t in enumerate(run["turns"], 1):
            if t["result"].get("reproduced"):
                yield path, n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paid", action="store_true", required=True)
    p.add_argument("directory", type=Path)
    d = p.parse_args().directory
    with ProcessPoolExecutor(3) as pool:
        jobs = [
            pool.submit(referee, path, n)
            for path, n in candidates(d)
            if not (d / "reviews" / f"{path.stem}-{n}.json").exists()
        ]
        for job in jobs:
            job.result()
