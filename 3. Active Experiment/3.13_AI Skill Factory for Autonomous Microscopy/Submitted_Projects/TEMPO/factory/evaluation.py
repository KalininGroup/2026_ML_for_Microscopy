"""Five-arm scientific comparison (A-E). Measured cells come only from recorded evidence; every other cell says 'not run'.

A  original baseline          team's original controllers (Control V4 ``original/``)                      - recorded (3 tasks)
B  one-shot LLM generation    first model draft per task, judged by the numerical oracle                    - recorded (oracle level)
C  LLM + execution feedback   model sees raw measured results of its previous attempt                       - partial record (autofocus chain)
D  structured diagnosis+repair  model sees the structured diagnosis JSON                                     - NOT RUN (script provided)
E  full autonomous factory    D + de-duplication memory + regression gate + deterministic selection + export - NOT RUN (script provided)

``python -m factory compare --run D --live`` executes missing arms on the developer's machine (needs API key + twin).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import Budget, ROOT, dump_json
from .scoring import TASKS, summarize_runs

ARMS = {
    "A": "Original baseline (team controllers)",
    "B": "One-shot LLM generation",
    "C": "LLM generation + execution feedback",
    "D": "Structured diagnosis + iterative repair",
    "E": "Full autonomous factory",
}
ARM_SETTINGS = {  # how the factory is configured to execute each missing arm
    "B": dict(feedback="none", budget=Budget(max_iterations=1, max_cost_usd=1.0), regression=False),
    "C": dict(feedback="raw", budget=Budget(max_iterations=4, max_cost_usd=2.0), regression=False),
    "D": dict(feedback="diagnosis", budget=Budget(max_iterations=4, max_cost_usd=2.0), regression=False),
    "E": dict(feedback="diagnosis", budget=Budget(max_iterations=4, max_cost_usd=2.0), regression=True),
}


def _hist():
    return json.loads((ROOT / "results" / "experiment_history.json").read_text())


def build_table() -> dict:
    h = _hist()
    cands = h["candidates"]
    rows = []
    # ---- A: originals in Control V4 package (valid sessions, unique seeds)
    for t in ("tem_autofocus", "eucentric_height", "center_c2_aperture"):
        orig = [c for c in cands if c["task"] == t and (c["acceptance"] == "baseline") and c["candidate_id"].startswith("v4-")]
        # the 'original/' sources are the ones labelled baseline in the history
        for c in orig:
            e = c["evaluations"]
            rows.append(dict(arm="A", task=t, status="measured (historical, simulator)", candidate=c["candidate_id"], n_unique_seeds=len({s for x in e for s in x["seeds"]}),
                             success_rate=c["success_rate"], clean_success_rate=c["clean_success_rate"], official_score=c["official_score"],
                             mean_runtime_s=(c["simulator_time_s"] / max(1, len({s for x in e for s in x["seeds"]}))) if c["simulator_time_s"] is not None else None,
                             camera_acquisitions=c["camera_acquisitions"], llm_calls=0, tokens=0, est_cost_usd=0.0, first_attempt_success=None, repair_success=None,
                             note="human-engineered; no LLM involved"))
    for t in ("find_particles", "raster_count"):
        rows.append(dict(arm="A", task=t, status="not applicable", note="no separate 'original' skill is recorded for this task in the Control V4 package"))
    # ---- B: first draft per task vs oracle
    for t in TASKS:
        first = next(c for c in cands if c["candidate_id"] == f"hist-{t}-r1")
        ok = first["status"] == "evaluated"
        rows.append(dict(arm="B", task=t, status="measured (historical, oracle level; first drafts that failed the oracle never reached the simulator)", candidate=first["candidate_id"],
                         first_attempt_success=ok, success_rate=first["success_rate"], clean_success_rate=first["clean_success_rate"], official_score=first["official_score"],
                         llm_calls=1, tokens=(first["input_tokens"] or 0) + (first["output_tokens"] or 0), est_cost_usd=first["estimated_cost_usd"],
                         note=("passed oracle; simulator numbers are for the composite skill set" if ok else f"rejected: {first['failure_reason'][:90]}")))
    # ---- C: autofocus chain is the only recorded loop with measured feedback
    af = [c for c in cands if c["task"] == "tem_autofocus" and c["candidate_id"].startswith("hist-")]
    rows.append(dict(arm="C", task="tem_autofocus", status="partial historical record: attempts 2-4 were prompted with failure text and, for attempt 4, measured simulator numbers, plus HUMAN-written guidance",
                     candidate=af[-1]["candidate_id"], first_attempt_success=False, repair_success=af[-1]["status"] == "evaluated", success_rate=af[-1]["success_rate"],
                     clean_success_rate=af[-1]["clean_success_rate"], official_score=af[-1]["official_score"], llm_calls=len(af),
                     tokens=sum((c["input_tokens"] or 0) + (c["output_tokens"] or 0) for c in af), est_cost_usd=sum(c["estimated_cost_usd"] or 0 for c in af),
                     note="not a controlled arm: guidance text was human-written"))
    for t in TASKS[1:]:
        ch = [c for c in cands if c["task"] == t and c["candidate_id"].startswith("hist-") and c["candidate_id"].split("-")[-1].startswith("r")]
        rows.append(dict(arm="C", task=t, status="partial historical record: repair prompts carried failure text and HUMAN-written hints", candidate=ch[-1]["candidate_id"],
                         first_attempt_success=ch[0]["status"] == "evaluated", repair_success=(ch[-1]["status"] == "evaluated") if len(ch) > 1 else None,
                         success_rate=ch[-1]["success_rate"], clean_success_rate=ch[-1]["clean_success_rate"], official_score=ch[-1]["official_score"], llm_calls=len(ch),
                         tokens=sum((c["input_tokens"] or 0) + (c["output_tokens"] or 0) for c in ch), est_cost_usd=sum(c["estimated_cost_usd"] or 0 for c in ch),
                         note="not a controlled arm"))
    for arm in ("D", "E"):
        for t in TASKS:
            rows.append(dict(arm=arm, task=t, status="NOT RUN", note="historical record has no such arm; controlled pilot: python -m factory ablation --pilot --live"))
    # ---- controlled live pilot (factory/ablation.py): only cells that were actually executed are filled
    for name_dir in sorted((ROOT / "results" / "ablation").glob("*/plan.json")) if (ROOT / "results" / "ablation").exists() else []:
        plan = json.loads(name_dir.read_text())
        sp = name_dir.parent / "summary.json"
        summ = json.loads(sp.read_text()) if sp.exists() else {}
        for arm in plan["arms"]:
            m = summ.get(arm)
            if not m or not m.get("done"):
                rows.append(dict(arm=f"{arm}*", task=plan["task"], status="UNMEASURED (controlled pilot not executed)", note=f"pilot {plan['name']}"))
                continue
            rows.append(dict(arm=f"{arm}*", task=plan["task"], status=f"measured (controlled live pilot '{plan['name']}', profile {plan['profile']})",
                             first_attempt_success=m.get("first_generation_valid"), repair_success=m.get("repaired"), clean_success_rate=m.get("clean_rate"),
                             official_score=m.get("official_score"), llm_calls=m.get("llm_calls"), tokens=(m.get("input_tokens") or 0) + (m.get("output_tokens") or 0),
                             est_cost_usd=m.get("est_cost_usd"), camera_acquisitions=m.get("acquisitions"), note=json.dumps({k: m.get(k) for k in ("iterations", "invalid_sources", "duplicates", "simulator_time_s", "stop_reason")})))
    return dict(arms=ARMS, rows=rows, caveats=[
        "Arms B/C come from the Refined-era logs (different prompts, human hints, composite simulator runs) and are NOT a controlled ablation.",
        "Arms D/E have never been executed in the historical record. Rows marked A*-E* come only from results/ablation/<pilot>/summary.json written by a live run of factory/ablation.py; absent files mean UNMEASURED.",
        "Official score = success_rate / (1 + mean_runtime_s/300). Official passes and clean passes are reported separately.",
        "Development seeds only (1-60 / validation 201-220). Final seeds 1001-1020 are never used."])


def write(out: Path | None = None) -> dict:
    out = Path(out or ROOT / "results")
    t = build_table()
    dump_json(t, out / "comparison_AE.json")
    cols = ["arm", "task", "status", "candidate", "n_unique_seeds", "first_attempt_success", "repair_success", "success_rate", "clean_success_rate", "official_score",
            "mean_runtime_s", "camera_acquisitions", "llm_calls", "tokens", "est_cost_usd", "note"]
    with (out / "comparison_AE.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in t["rows"]:
            w.writerow(["" if r.get(c) is None else (f"{r[c]:.6g}" if isinstance(r.get(c), float) else r[c]) for c in cols])
    return t
