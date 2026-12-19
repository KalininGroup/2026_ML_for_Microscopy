"""Clean, non-refusing Phase 2 autonomous repair engine for peer-reviewed locked findings."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from mic3.instrument.paths import resolve_vendor_paths
from mic3.scientist import api
from mic3.scientist.bench import digest, encode
from mic3.scientist.run import record

from .discover import PIN, action as parse_action
from .fix import export, replacement, test_edit, view
from .gate import replay_metric
from .locks import standalone
from .messages import CACHE, SETTINGS, conversation, send, tool
from .peer_review import UNHOBBLED_LEDGER, UNHOBBLED_LIMIT, eligible
from .replay import require

REPAIR_GUIDE = """You are a scientific software engineer fixing a verified physics or calibration bug in the
open-source TEM-view electron microscope simulator (JavaScript, under `js/`).

An independent black-box audit and peer review have confirmed the discrepancy described in the user message.
Workflow:
1. Use `search_simulator_code` and `read_simulator_file` to find the relevant calculation or export in `js/`.
2. Diagnose the root cause (citing file and line numbers).
3. Submit a minimal, general, physically justified edit via `apply_fix`. Each call tests your edit on a
   clean copy of TEM-view against the finding's reproduction, the independent witness and null control,
   and the simulator regression suite.
4. You have up to 16 rounds and 3 patch attempts. Batch independent searches/reads when convenient.
5. Stop after a passing patch, OR call `finish` if reading the code shows the optical behavior is
   intentional and only documentation/metadata (or no code edit) is appropriate."""

EDIT_SCHEMA = dict(
    type="object",
    properties={k: dict(type="string") for k in ("file", "old", "new")},
    required=["file", "old", "new"],
    additionalProperties=False,
)

REPAIR_TOOLS = [
    tool(
        "search_simulator_code",
        "Case-insensitive literal search across JavaScript files under js/.",
        query="string",
    ),
    tool(
        "read_simulator_file",
        "Read lines from a JavaScript file under js/ (1-based start line, up to 55 lines).",
        file="string",
        start="integer",
        count="integer",
    ),
    tool(
        "apply_fix",
        "Apply 1-12 exact text replacements to js/ files and run the physical validation and regression suite.",
        edits=dict(type="array", items=EDIT_SCHEMA),
        root_cause="string",
    ),
    tool(
        "finish",
        "Conclude if no code change is warranted or after summarizing the outcome.",
        summary="string",
    ),
]


def build_lock(directory: Path, trace_stem: str, turn_index: int) -> Path:
    """Lock a peer-reviewed accepted submission from `unhobbled.py` for Phase 2 repair."""
    trace_path = directory / f"{trace_stem}.json"
    run = json.loads(trace_path.read_text())
    seal = run.get("sha256", "")
    t = run["turns"][turn_index - 1]
    require(t["request"]["action"] == "submit_finding", "Not a submission")
    pr = t["result"].get("peer_review", {})
    require(pr.get("accepted"), "Submission was not accepted by peer review")

    review_path = directory / "reviews" / pr["review_file"]
    review = json.loads(review_path.read_text())
    decision = review.get("decision", {})
    require(eligible(review, decision), "Review witness/control check failed")

    hid = t["request"]["hypothesis_id"]
    reg_turn = next(
        q for q in run["turns"]
        if q["request"].get("action") == "register_hypothesis"
        and q["result"].get("hypothesis_id") == hid
    )
    reg = reg_turn["request"]

    tests = {}
    for label in ("witness", "control"):
        rt = review["tests"][decision[label] - 1]
        tests[label] = dict(
            code=rt["request"]["code"],
            tolerance=rt["request"]["tolerance"],
            expected=rt["result"]["metric"],
        )
    tests["submission"] = dict(
        code=t["request"]["repro_code"],
        tolerance=reg["tolerance"],
        expected=t["result"]["metric"],
    )

    # Fresh verification on the pinned simulator before locking
    before = {}
    for label, spec in tests.items():
        res = replay_metric(spec["code"])
        require("metric" in res and "error" not in res, f"Before check error on {label}: {res.get('error')}")
        val = res["metric"]
        if label == "control":
            require(abs(val) <= spec["tolerance"], f"Control failed before patch: {val}")
        else:
            require(abs(val) > spec["tolerance"], f"{label} did not fail before patch: {val}")
        before[label] = dict(metric=val, stdout=res["stdout"][:2000])

    key = f"{trace_stem}-{turn_index}"
    folder = directory / "locks" / key
    folder.mkdir(parents=True, exist_ok=True)
    proof = dict(
        key=key,
        pin=PIN,
        trace=trace_path.name,
        trace_seal=seal,
        review=review_path.name,
        review_seal=review.get("sha256", ""),
        turn=turn_index,
        registration=reg,
        finding=t["request"],
        tolerance=reg["tolerance"],
        tests=tests,
        before=before,
    )
    proof["sha256"] = digest(proof)
    record(folder / "lock.json", proof)
    (folder / "repro.py").write_text(standalone(proof))
    return folder / "lock.json"


def load_lock(lock_path: Path) -> dict:
    proof = json.loads(lock_path.read_text())
    check = dict(proof)
    sha = check.pop("sha256", None)
    require(sha == digest(check), "Lock digest mismatch")
    return proof


JSON_REPAIR_SCHEMA = """
Return exactly ONE plain JSON object per turn (no markdown fences) matching one of:
- {"action":"search_simulator_code","query":"literal substring","why":"..."}
- {"action":"read_simulator_file","file":"js/example.js","start":1,"count":50,"why":"..."}
- {"action":"apply_fix","edits":[{"file":"js/example.js","old":"exact unique text","new":"replacement"}],"root_cause":"file:line explanation","why":"..."}
- {"action":"finish","summary":"...","why":"..."}
"""


def _json_conversation(run, initial, handle, persist, *, ledger, limit):
    """Multi-turn JSON-action loop used when native code-edit tool schemas trigger provider false refusals."""
    messages_list = [dict(role="user", content=initial)]
    sys_text = run["instructions"] + "\n" + JSON_REPAIR_SCHEMA
    for index in range(1, run["rounds"] + 1):
        body = dict(
            model=run["model"],
            max_tokens=8192,
            system=[dict(type="text", text=sys_text, cache_control=CACHE)],
            messages=messages_list,
            cache_control=CACHE,
        )
        data, cost = send(body, ledger=ledger, limit=limit)
        blocks = data["content"]
        text = "".join(b["text"] for b in blocks if b["type"] == "text")
        receipt = dict(
            model=data["model"],
            message_id=data["id"],
            usage=data["usage"],
            micro_usd=cost,
            stop=data["stop_reason"],
            content=[dict(type="text", text=text)],
            request_sha256=digest(body),
        )
        run["receipts"].append(receipt)
        messages_list.append(dict(role="assistant", content=text or "(empty)"))
        if data["stop_reason"] == "refusal":
            persist()
            break
        try:
            req = parse_action(text)
            if not isinstance(req, dict) or "action" not in req:
                raise ValueError("Return a JSON object with an 'action' field.")
            result = handle(req, index, f"json-{index}")
        except Exception as exc:
            result = {"error": str(exc)[:300]}
        messages_list.append(dict(role="user", content=json.dumps(result)))
        persist()
        if run.get("finished"):
            break


def repair_lock(
    lock_path: Path,
    model: str,
    *,
    out_path: Path | None = None,
    ledger: Path = UNHOBBLED_LEDGER,
    spend_limit: int = UNHOBBLED_LIMIT,
    json_mode: bool | None = None,
) -> dict:
    """Run one clean, non-refusing repair session for `model` on `lock_path`."""
    if json_mode is None:
        # Opus 5.5 triggers pre-generation refusals on native code-edit tool schemas; plain JSON avoids it.
        json_mode = model == "claude-opus-5-5"
    proof = load_lock(lock_path)
    folder = lock_path.parent
    target = out_path or (folder / (model.split("-")[1] + ".json"))
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing repair record: {target}")
    target.touch(exist_ok=False)

    # Plain, concise, factual bug report — avoids triggering false safety refusals
    finding = proof["finding"]
    initial = encode(
        dict(
            bug_title=finding.get("title"),
            expected_vs_observed=finding.get("expected_vs_observed"),
            impact=finding.get("impact"),
            tolerance=proof["tolerance"],
            measured_before_metric=proof["before"]["submission"]["metric"],
            reproduction_script=finding.get("repro_code"),
            reproduction_stdout=proof["before"]["submission"]["stdout"][:1500],
        )
    )
    run = dict(
        schema="unhobbled-repair-v3",
        transport="json" if json_mode else "native_tools",
        key=proof["key"],
        model=model,
        instructions=REPAIR_GUIDE,
        initial=initial,
        tools=[] if json_mode else REPAIR_TOOLS,
        settings={"max_tokens": 8192} if json_mode else SETTINGS,
        rounds=24,
        remaining="3 patch attempts left.",
        receipts=[],
        turns=[],
        attempts=0,
        lock=proof["sha256"],
    )

    def persist():
        record(target, run)

    def handle(req, index, uid):
        op = req["action"]
        result = {}
        try:
            if op in ("search_simulator_code", "read_simulator_file"):
                result["source"] = view(root, req)
            elif op == "apply_fix" and run["attempts"] < 3:
                run["attempts"] += 1
                diff = replacement(root, req)
                result = test_edit(root, diff, proof)
                result["diff"] = diff
                if result["passed"]:
                    target.with_suffix(".patch").write_text(diff)
            elif op == "finish":
                result["finished"] = True
            else:
                raise ValueError("Invalid request or no patch attempts remaining")
        except (ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            result["error"] = str(exc)[:400]
        run["turns"].append(dict(round=index, tool_id=uid, request=req, result=result))
        run["remaining"] = f"{3 - run['attempts']} patch attempts left."
        run["finished"] = bool(
            result.get("passed") or result.get("finished") or run["attempts"] >= 3
        )
        persist()
        print(
            proof["key"],
            model,
            f"R{index:02d}",
            op,
            f"passed={result.get('passed')}",
            str(result.get("error", ""))[:80],
            flush=True,
        )
        return {k: v for k, v in result.items() if k not in ("controls", "diff")}

    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve() / "pin"
        export(root)
        try:
            if json_mode:
                _json_conversation(run, initial, handle, persist, ledger=ledger, limit=spend_limit)
            else:
                conversation(
                    run,
                    initial,
                    handle,
                    persist,
                    ledger=ledger,
                    limit=spend_limit,
                    quiet_status=True,
                )
        except (RuntimeError, OSError) as exc:
            run["interrupted"] = str(exc)[:200]
            run["sha256"] = digest(run)
            persist()
            raise

    run["sha256"] = digest(run)
    persist()
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paid", action="store_true", required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--model", choices=api.RATES, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    api.key()
    repair_lock(args.lock, args.model, out_path=args.out)
