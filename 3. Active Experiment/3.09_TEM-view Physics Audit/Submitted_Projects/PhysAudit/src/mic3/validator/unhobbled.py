"""Unhobbled, peer-reviewed single-agent AI scientist validator for TEM-view.

Design principles (aligned with Anthropic's 'Unhobbling Agent Harnesses'):
- Single general frontier model (no forced specialist sub-agent silos).
- Verbatim Challenge 4 README as the task brief — zero bug hints, zero defect catalog, zero equations.
- Generous runway (300 acquisitions, 75 rounds, 25 Valency calls, 6 CPU abTEM oracle calls) without
  aggressive per-turn countdown spam.
- Clean separation between lightweight exploration (`explore`) and formal pre-registered hypothesis
  testing (`register_hypothesis` + `run_experiment`).
- Live independent peer review inside `submit_finding` returning accept / revise / reject feedback
  directly to the investigator so it can refine framing (or withdraw confounders) like a real scientist.
- Hard structural boundaries kept intact: libseccomp kernel sandbox, metered public kit broker,
  Valency literature provenance, and SHA-256 evidence locking before any source inspection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from mic3.instrument.client import Instrument
from mic3.instrument.paths import resolve_vendor_paths
from mic3.scientist import api
from mic3.scientist.bench import digest, encode
from mic3.scientist.run import record
from mic3.scientist.valency import live

from .discover import PIN, inspect
from .literature import detail
from .messages import SETTINGS, conversation, tool
from .peer_review import UNHOBBLED_LEDGER, UNHOBBLED_LIMIT, run_peer_review
from .sandbox import Meter, execute

LIST = dict(type="array", items=dict(type="string"))
DOMAINS = ["optics", "contrast", "probe", "detectors", "spectroscopy", "scripting"]

TOOLS = [
    tool(
        "valency_search",
        "Search scientific literature via live Valency MCP. Provide `query_optional` for semantic search "
        "OR `paper_id` for the full abstract of an already-returned paper.",
        query_optional="string",
        paper_id="string",
    ),
    tool(
        "explore",
        "Run a quick exploratory Python snippet (at most 4 acquisitions per call, up to 8 explore calls total) "
        "on a fresh instrument to inspect array keys/shapes before registering formal hypotheses.",
        code="string",
    ),
    tool(
        "register_hypothesis",
        "Pre-register a falsifiable quantitative hypothesis before formal measurement. Supply `code_optional` "
        "to immediately run the first experiment under the new hypothesis_id. Define `metric` as a signed "
        "discrepancy expected to be 0 under the null, with positive absolute `tolerance`.",
        title="string",
        domain=dict(type="string", enum=DOMAINS),
        citation_id="string",
        physical_law="string",
        prediction="string",
        tolerance="number",
        sampling_control="string",
        code_optional="string",
    ),
    tool(
        "run_experiment",
        "Run a formal experiment in Python on a fresh instrument under a registered `hypothesis_id`.",
        hypothesis_id="string",
        code="string",
    ),
    tool(
        "submit_finding",
        "Submit a confirmed anomaly for fresh replication AND live independent peer review. "
        "Your `repro_code` must acquire fresh data and set the same signed `metric`. "
        "Peer review returns `accept`, `revise` (with critique so you can refine and resubmit once), "
        "or `reject` (with counter-evidence if confounded).",
        hypothesis_id="string",
        title="string",
        expected_vs_observed="string",
        impact="string",
        citations=LIST,
        repro_code="string",
    ),
    tool(
        "finish",
        "Conclude the audit after thoroughly covering all six domains. Summarize accepted findings, "
        "verified-correct physics, and withdrawn/rejected candidates.",
        summary="string",
        verified_correct=LIST,
        rejected=LIST,
    ),
]

UNHOBBLED_RULES = """
You are an autonomous experimental scientist conducting a comprehensive black-box physics and
instrument audit of TEM-view. You have no access to simulator source code.

Scientific method & breadth:
- Audit ALL SIX areas in the brief thoroughly: optics, contrast/diffraction, probe/Ronchigram,
  detectors/dose, spectroscopy (EELS & EDS), and scripting/knob-vs-state. Do not stop after 1-2 bugs.
- Cover all relevant operating modes listed in `tem.info()["modes"]` (e.g., TEM, STEM, diffraction,
  CBED, 4D-STEM, Ronchigram, EELS, EDS, holography, Lorentz TEM), not just the default mode.
- Where a physical behavior depends on multiple instrument parameters (`tem.profile_fields()`), isolate
  individual parameters one at a time (suppressing dominant terms) rather than testing only defaults.
- Check repeated acquisitions (frame independence / averaging), mode-switching state consistency,
  and sampling, saturation, convention, and finite-size confounders before submitting.
- Use `valency_search` to ground hypotheses in real scientific literature. Clearly distinguish what a
  retrieved abstract establishes versus what you derive analytically.
- Use `explore` ONLY for brief initial inspection of array keys/shapes (capped at 8 explore calls total).
  For all systematic measurements, use `valency_search` + `register_hypothesis` (with `code_optional`
  to run immediately) and `run_experiment`.
- **Submit findings as you go—never hoard anomalies until the end!** As soon as you confirm a real
  discrepancy with a control, immediately call `submit_finding` so it receives fresh replication and
  live independent peer review while you still have plenty of rounds to revise or move to the next domain.
- When peer review returns `revise`, read the critique carefully—you may either refine your claim/controls
  and resubmit once under the same `hypothesis_id` (keeping the same `metric` definition), or register a
  narrower follow-up hypothesis and submit that. If peer review returns `reject` with a valid confounder,
  verify and withdraw cleanly.

Python execution environment (each call runs in a fresh isolated sandbox):
- Predefined: `np`, `scipy`, `fft`, `ndimage`, `optimize`, `signal`, `special`, `stats`, and `tem`.
- No filesystem, shell, or network access. Print compact results (first 6000 chars returned).
- Public `tem` methods: `tem.set(**kw)`, `tem.profile()`, `tem.set_profile({**tem.profile(), ...})`,
  `tem.info()`, `tem.profile_fields()`, `tem.use_preset(key)`, `tem.state()`, `tem.structure()`,
  `tem.aberrations(**kw)`, `tem.step(n)`, `tem.fresh_specimen()`, `tem.abtem_request(...)`,
  `a = tem.acquire()` (`a.arrays` dict of NumPy arrays, `a.meta` dict), and `tem.oracle()` (call
  `tem.acquire()` once in that mode first; up to 6 CPU abTEM quick references in `tem` mode
  [fov<=10 nm, thickness<=5 nm] or `diff` mode [fov<=10 nm, thickness<=25 nm]).
- In `run_experiment` and `submit_finding`, assign a finite scalar to `metric` matching your registered
  signed discrepancy (expected 0 under the null).
- You have generous runway (300 acquisitions, 75 rounds, 25 Valency lookups). You can batch multiple
  independent tool calls in a single round. Call `finish` only once all six domains have been audited.
"""


def _candidates(run: dict) -> dict[str, dict]:
    return {
        t["result"]["hypothesis_id"]: t
        for t in run["turns"]
        if "hypothesis_id" in t["result"] and t["request"].get("action") == "register_hypothesis"
    }


def _dispatch(
    run: dict,
    req: dict,
    meter: Meter,
    reviews_dir: Path,
    blobs_dir: Path,
    *,
    enable_peer_review: bool = True,
    ledger: Path = UNHOBBLED_LEDGER,
    limit: int = UNHOBBLED_LIMIT,
) -> dict:
    action = req["action"]
    turns = run["turns"]
    papers = {p["id"] for t in turns for p in t["result"].get("papers", [])}

    if action == "finish":
        return {"finished": True}

    if action == "valency_search":
        if sum("papers" in t["result"] for t in turns) >= run["search_limit"]:
            raise ValueError("Search limit reached")
        if req.get("paper_id"):
            if req["paper_id"] not in papers:
                raise ValueError("Use a paper_id returned by a previous search")
            return detail(req["paper_id"])
        query = req.get("query") or req.get("query_optional")
        if not query or not isinstance(query, str):
            raise ValueError("Provide query_optional or paper_id")
        return live(query)

    if action == "explore":
        if sum(1 for t in turns if t["request"].get("action") == "explore") >= 8:
            raise ValueError(
                "Explore allowance (8 calls) reached. Use valency_search + register_hypothesis (with code_optional) and run_experiment."
            )
        code = req.get("code")
        if not isinstance(code, str) or not code.strip() or len(code) > 16000:
            raise ValueError("Invalid code")
        if meter.used >= meter.limit:
            raise ValueError("Acquisition budget exhausted")
        start_used = meter.used
        explore_cap = min(meter.limit, start_used + 4)

        def bounded_call(tem, name, args, kwargs):
            if name == "acquire" and meter.used >= explore_cap:
                raise PermissionError("Explore is capped at 4 acquisitions per call; use register_hypothesis/run_experiment for sweeps.")
            return meter.call(tem, name, args, kwargs)

        with Instrument() as inst:
            res = execute(
                code,
                lambda *a: bounded_call(inst.tem, *a),
                timeout=120,
                memory_mb=3072,
                cpu_s=45,
            )
        return res

    if action == "register_hypothesis":
        if not all(
            isinstance(req.get(k), str) and req[k].strip()
            for k in ("title", "domain", "physical_law", "prediction", "sampling_control")
        ):
            raise ValueError("Incomplete registration")
        if req.get("citation_id") not in papers:
            raise ValueError("Register with a citation_id returned by valency_search first")
        tol = req.get("tolerance")
        if type(tol) not in (int, float) or not math.isfinite(tol) or tol <= 0:
            raise ValueError("Positive numeric tolerance required")
        sha = digest([req, [t["hash"] for t in turns]])
        return dict(hypothesis_id="H" + str(len(_candidates(run)) + 1), sha256=sha)

    if action not in ("run_experiment", "submit_finding"):
        raise ValueError("Unknown action")

    hid = req.get("hypothesis_id")
    registration = _candidates(run).get(hid)
    if not registration:
        return {"error": "GATE_REFUSED: register_hypothesis first"}
    reg = registration["request"]
    if digest([reg, [t["hash"] for t in turns[: turns.index(registration)]]]) != registration["result"]["sha256"]:
        return {"error": "GATE_REFUSED: registration digest mismatch"}

    submit = action == "submit_finding"
    if submit:
        if not all(req.get(k) for k in ("title", "expected_vs_observed", "impact", "repro_code")):
            raise ValueError("Incomplete submission")
        if set(req.get("citations", [])) - papers:
            raise ValueError("Unknown citation ID")
        prior_submits = [
            t
            for t in turns
            if t["request"].get("action") == "submit_finding"
            and t["request"].get("hypothesis_id") == hid
        ]
        if any(t["result"].get("peer_review", {}).get("accepted") for t in prior_submits):
            raise ValueError("This hypothesis already has an accepted peer-reviewed finding")
        if len(prior_submits) >= 2:
            raise ValueError("At most one revision resubmission per hypothesis")
        prior = [
            t["result"]["metric"]
            for t in turns
            if t["request"].get("hypothesis_id") == hid
            and t["request"].get("action") == "run_experiment"
            and t["result"].get("outside")
        ]
        if not prior:
            raise ValueError("Need an outside-tolerance run_experiment for this hypothesis first")

    code = req["repro_code" if submit else "code"]
    if not isinstance(code, str) or len(code) > 20000:
        raise ValueError("Invalid code")
    if meter.used >= meter.limit:
        raise ValueError("Acquisition budget exhausted")

    with Instrument() as inst:
        result = execute(
            code,
            lambda *a: meter.call(inst.tem, *a),
            timeout=150,
            memory_mb=3072,
            cpu_s=45,
            max_calls=512,
        )

    measured = any(c["method"] == "acquire" and "arrays" in c["response"] for c in result["calls"])
    if "metric" in result and "error" not in result and measured:
        metric = result["metric"]
        result["outside"] = abs(metric) > reg["tolerance"]
        if submit:
            result["reproduced"] = result["outside"] and any(
                v * metric > 0 and abs(v - metric) <= max(reg["tolerance"], 0.10 * abs(v))
                for v in prior
            )
    if submit and not result.get("reproduced"):
        result["status"] = "Reproduction did not match prior out-of-tolerance sign/magnitude. Check code."
        return result

    if submit and result.get("reproduced") and enable_peer_review:
        cited_ids = {reg["citation_id"], *req.get("citations", [])}
        cited_papers = [
            p
            for q in turns
            for p in q["result"].get("papers", [])
            if p["id"] in cited_ids
        ]
        # Deduplicate papers by id keeping longest passage
        by_id: dict[str, dict] = {}
        for p in cited_papers:
            if p["id"] not in by_id or len(p.get("passage", "")) > len(by_id[p["id"]].get("passage", "")):
                by_id[p["id"]] = p
        seq = len(turns) + 1
        stem = run["model"].split("-")[1]
        rev_path = reviews_dir / f"{stem}-{seq}.json"
        review_feedback = run_peer_review(
            rev_path,
            registration=reg,
            finding=req,
            evidence_stdout=result.get("stdout", ""),
            evidence_metric=result["metric"],
            papers=list(by_id.values()),
            manual=run["instrument"],
            blobs_dir=blobs_dir,
            session_tag=f"{stem}-{seq}",
            ledger=ledger,
            limit=limit,
        )
        result["peer_review"] = review_feedback
    return result


def investigate(
    path: Path,
    model: str,
    *,
    acq_limit: int = 300,
    rounds: int = 75,
    search_limit: int = 25,
    oracle_limit: int = 6,
    enable_peer_review: bool = True,
    ledger: Path = UNHOBBLED_LEDGER,
    spend_limit: int = UNHOBBLED_LIMIT,
) -> dict:
    paths = resolve_vendor_paths()
    if (
        subprocess.check_output(["git", "-C", paths.temview_root, "rev-parse", "HEAD"], text=True).strip()
        != PIN
    ):
        raise ValueError("Wrong TEM-view commit pin")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    challenge = (paths.kit_dir.parent / "challenges/04-physics-audit/README.md").read_text()
    run = dict(
        schema="unhobbled-v3",
        model=model,
        arm="live",
        pin=PIN,
        instructions=challenge + UNHOBBLED_RULES,
        instrument=inspect(),
        settings=SETTINGS,
        tools=TOOLS,
        rounds=rounds,
        search_limit=search_limit,
        oracle_limit=oracle_limit,
        limit=acq_limit,
        turns=[],
        receipts=[],
        used=0,
    )
    blobs_dir = path.parent / "arrays"
    reviews_dir = path.parent / "reviews"
    meter = Meter(
        limit=acq_limit,
        blobs=blobs_dir,
        oracle_limit=oracle_limit,
        allow_diff_oracle=True,
    )

    def persist():
        record(path, run)

    def perform(req, index, uid):
        try:
            result = _dispatch(
                run,
                req,
                meter,
                reviews_dir,
                blobs_dir,
                enable_peer_review=enable_peer_review,
                ledger=ledger,
                limit=spend_limit,
            )
        except Exception as exc:
            result = {
                "error": str(exc)[:300]
                if isinstance(exc, (ValueError, TypeError, KeyError, PermissionError))
                else f"{type(exc).__name__}: {str(exc)[:200]}"
            }
        t = dict(round=index, tool_id=uid, request=req, result=result, used=meter.used)
        t["hash"] = digest(t)
        run["turns"].append(t)
        run["used"] = meter.used
        left = meter.limit - meter.used
        accepted_n = sum(
            1
            for q in run["turns"]
            if q["request"].get("action") == "submit_finding"
            and q["result"].get("peer_review", {}).get("accepted")
        )
        run["remaining"] = f"{left} acquisitions left."
        run["checkpoint_note"] = (
            f"[Checkpoint: round {index}/{run['rounds']}, {meter.used}/{meter.limit} acquisitions used, "
            f"{accepted_n} peer-reviewed findings accepted so far. Submit confirmed findings promptly.]"
        )
        if left <= max(30, int(0.15 * meter.limit)):
            run["low_budget_note"] = f"Budget note: {left} acquisitions remaining out of {meter.limit}."
        run["finished"] = bool(result.get("finished"))
        persist()
        pr = result.get("peer_review", {})
        pr_str = f"review={pr.get('verdict')}" if pr else ""
        print(
            path.name,
            f"R{index:02d}",
            req["action"],
            req.get("title", "")[:55],
            f"acq={meter.used}/{meter.limit}",
            result.get("error", "")[:50],
            result.get("metric", ""),
            pr_str,
            flush=True,
        )
        return {k: v for k, v in result.items() if k != "calls"}

    def handle(req, index, uid):
        code = req.pop("code_optional", None)
        if "query_optional" in req:
            req["query"] = req.pop("query_optional")
        result = perform(req, index, uid)
        if code and "hypothesis_id" in result:
            experiment = dict(
                action="run_experiment",
                code=code,
                hypothesis_id=result["hypothesis_id"],
                why=req["why"],
            )
            return dict(result, experiment=perform(experiment, index, uid))
        return result

    run["remaining"] = f"{acq_limit} acquisitions left."
    persist()
    conversation(
        run,
        "Public instrument manual and initial state: " + encode(run["instrument"]),
        handle,
        persist,
        ledger=ledger,
        limit=spend_limit,
        quiet_status=True,
    )
    run["sha256"] = digest(run)
    persist()
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paid", action="store_true", required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--model", choices=api.RATES, required=True)
    p.add_argument("--acquisitions", type=int, default=300)
    p.add_argument("--rounds", type=int, default=75)
    p.add_argument("--no-peer-review", action="store_true")
    args = p.parse_args()
    api.key()
    api.key("VALENCY_TOKEN")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out = args.directory / (args.model.split("-")[1] + ".json")
    investigate(
        out,
        args.model,
        acq_limit=args.acquisitions,
        rounds=args.rounds,
        enable_peer_review=not args.no_peer_review,
    )
