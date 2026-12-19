"""Consolidate the genuine historical evidence in experiments/ into results/*.

Rules: only recorded values are used; anything not recorded stays ``null`` (CSV: empty); estimated and measured costs are
separate columns; repeated evaluations of the same (task, source, seed) are counted ONCE in per-candidate statistics (the
repeats stay listed under ``evaluations``). Re-validation of recorded model output is done with the CURRENT sandbox/diagnoser,
so the diagnoses attached to historical rejections are produced by the code in this repository, not copied from old notes.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from . import diagnosis
from .config import ROOT, dump_json, PRICE_USD_PER_MTOK_INPUT, PRICE_USD_PER_MTOK_OUTPUT
from .memory import blank_candidate
from .parsing import canonical_hash, extract_code, source_hash, ParseError
from .sandbox import check_kernel
from .scoring import summarize_runs, TASKS

EXP = ROOT / "experiments"
REF = EXP / "refined_factory" / "records"
V4 = EXP / "control_v4"
PILOT = EXP / "pilot" / "dashboard_evidence.json"
V4_SRC = ROOT / "results" / "control_v4_source"
MODEL_DEFAULT = "claude-sonnet-5"
COST_BASIS = f"ESTIMATE: measured tokens x ${PRICE_USD_PER_MTOK_INPUT}/Mtok in + ${PRICE_USD_PER_MTOK_OUTPUT}/Mtok out (same formula as the recorded ledger); no billed amount is available"
DEV_RUNSETS = {"development", "previous combined", "stress", "registered", "trial1", "trial2", "focus paired", "focus regression"}  # = the 'Dev s' definition of the Refined write-up


def _j(p: Path):
    return json.loads(Path(p).read_text())


def _rd(p: Path):
    return Path(p).read_text() if Path(p).exists() else None


def _usage(p: Path) -> dict:
    u = _j(p)
    return dict(model_id=u.get("model_id"), input_tokens=u["usage"]["prompt_tokens"], output_tokens=u["usage"]["completion_tokens"],
                estimated_cost_usd=u.get("estimated_usd"), ledger_id=u.get("ledger_id"), stop_reason=u.get("stop_reason"))


def _planner_or_kernel_check(task: str, src: str):
    try:
        code = extract_code(src)
    except ParseError as e:
        return None, dict(ok=False, stage="parse", code="PARSE", message=str(e)), diagnosis.diagnose_parse_error(task, str(e))
    chk = check_kernel(task, code, profile="pinned-d6834ac")   # recorded replies were judged on the historical benchmark
    return code, chk, (diagnosis.diagnose_check(task, chk) if not chk["ok"] else [])


def _eval_block(partition, seeds, runs, source_file, extra=None):
    s = summarize_runs(runs)
    return dict(partition=partition, seeds=seeds, n=s["n"], official_passes=s["official_passes"], clean_passes=s["clean_passes"],
                success_rate=s["success_rate"], clean_rate=s["clean_rate"], mean_seconds=s["mean_seconds"], score=s["score"], source_file=source_file, **(extra or {}))


# ----------------------------------------------------------------------------------------- Refined-era LLM attempts
def refined_candidates():
    out, calls, repairs = [], [], []
    dev = _j(REF / "full-01" / "dev.json")
    # ---- autofocus planner (adaptive-01)
    prev = None
    for n in (1, 2, 3, 4):
        d = REF / "adaptive-01" / f"attempt-{n}"
        u = _usage(d / "usage.json")
        prompt, prop = _rd(d / "prompt.txt"), _rd(d / "proposal.txt") or ""
        code, chk, diags = _planner_or_kernel_check("tem_autofocus", prop)
        cid = f"hist-tem_autofocus-r{n}"
        rec = blank_candidate(task="tem_autofocus", algorithm_version="refined-adaptive-01", candidate_id=cid, parent_id=prev, iteration=n,
                              prompt=prompt, source=code, source_hash=source_hash(prop) if prop else None, canonical_hash=canonical_hash(code) if code else None,
                              evidence_kind="historical", authorship="llm-generated planner inside human-written autofocus adapter", diagnoses=diags,
                              measured_cost_usd=None, **{k: v for k, v in u.items() if k in ("model_id", "input_tokens", "output_tokens", "estimated_cost_usd")})
        rec["human_intervention"] = "task prompt human-authored; no per-attempt edit recorded" if n == 1 else "human-written guidance text appended to the repair prompt (scripted in adaptive.py)"
        if n == 1:
            rec.update(status="parse_error", acceptance="rejected", failure_reason="empty reply: completion hit the 3500-token cap (recorded completion_tokens=3500, proposal.txt is empty)")
        elif (d / "rejected.txt").exists():
            rec.update(status="rejected_oracle", acceptance="rejected", failure_reason=_rd(d / "rejected.txt")[:300])
        else:
            res = _j(d / "result.json")
            runs = res["tasks"]["tem_autofocus"]["runs"]
            ev = _eval_block("dev", [r["seed"] for r in runs], runs, f"adaptive-01/attempt-{n}/result.json", dict(acquisitions=res["acquisitions"]["tem_autofocus"]))
            dec = _j(d / "decision.json")
            rec.update(status="evaluated", acceptance="promoted_to_validation" if dec["advance_to_validation"] else "not_promoted", success_rate=ev["success_rate"],
                       clean_success_rate=ev["clean_rate"], official_score=ev["score"], simulator_time_s=sum(r["seconds"] for r in runs),
                       camera_acquisitions=sum(res["acquisitions"]["tem_autofocus"]), evaluations=[ev],
                       notes=f"reference (17-frame team planner) score {dec['reference']['score']:.4f}; candidate {dec['candidate']['score']:.4f}, frames {dec['candidate']['frames'][0]}, worst |defocus| {dec['candidate']['worst_nm']:.1f} nm")
        out.append(rec); prev = cid
        calls.append(dict(call_id=u["ledger_id"], source="refined_factory/adaptive-01", task="tem_autofocus", candidate_id=cid, purpose="kernel_generation" if n == 1 else "kernel_repair", **u))
    # ---- numerical kernels (full-01)
    for task in ("eucentric_height", "center_c2_aperture", "find_particles", "raster_count"):
        prev, last_ok = None, None
        for n in (1, 2, 3, 4):
            d = REF / "full-01" / task / str(n)
            if not d.exists():
                continue
            u = _usage(d / "usage.json")
            prompt, prop = _rd(d / "request.txt"), _rd(d / "proposal.txt")
            code, chk, diags = _planner_or_kernel_check(task, prop)
            cid = f"hist-{task}-r{n}"
            rec = blank_candidate(task=task, algorithm_version="refined-full-01", candidate_id=cid, parent_id=prev, iteration=n, prompt=prompt, source=code,
                                  source_hash=source_hash(prop), canonical_hash=canonical_hash(code) if code else None, evidence_kind="historical",
                                  authorship="llm-generated kernel inside human-written adapter", diagnoses=diags,
                                  **{k: v for k, v in u.items() if k in ("model_id", "input_tokens", "output_tokens", "estimated_cost_usd")})
            rec["human_intervention"] = ("task prompt human-authored (contains calibrated task constants); no per-attempt edit recorded" if n == 1
                                         else "human-written hint text appended to the repair prompt (scripted in synthesize.py)")
            if (d / "failure.txt").exists():
                rec.update(status="rejected_oracle", acceptance="rejected", failure_reason=_rd(d / "failure.txt")[:300],
                           notes=f"re-validated with current sandbox: ok={chk['ok']}, code={chk.get('code')}")
            else:
                cases = _j(d / "checks.json")["passed"]
                blk = dev["tasks"][task]
                ev = _eval_block("dev", [r["seed"] for r in blk["runs"]], blk["runs"], "full-01/dev.json",
                                 dict(acquisitions=dev["acquisitions"].get(task), composite=True))
                rec.update(status="evaluated", acceptance="accepted_into_adapter", success_rate=ev["success_rate"], clean_success_rate=ev["clean_rate"], official_score=ev["score"],
                           simulator_time_s=sum(r["seconds"] for r in blk["runs"]), camera_acquisitions=sum(dev["acquisitions"][task]) if dev["acquisitions"].get(task) else None,
                           evaluations=[ev], notes=f"passed {cases} oracle cases (re-verified now: ok={chk['ok']}, cases={chk.get('oracle', {}).get('cases')}); "
                                                   "simulator numbers are for the composite skill set on development seeds 1-3, not for this kernel in isolation")
                last_ok = cid
            out.append(rec); prev = cid
            calls.append(dict(call_id=u["ledger_id"], source="refined_factory/full-01", task=task, candidate_id=cid, purpose="kernel_generation" if n == 1 else "kernel_repair", **u))
        # parameter repairs (find_particles only)
        if task == "find_particles":
            hist = _j(REF / "full-01" / "repair" / "history.json")
            for i in (1, 2):
                r = _j(REF / "full-01" / "repair" / str(i) / "find_particles.json")
                trial = _j(REF / "full-01" / "repair" / f"trial{i}.json")
                fp = trial["tasks"]["find_particles"]["runs"]
                ev = _eval_block("dev (seed 4 only)", [4], fp, f"full-01/repair/trial{i}.json")
                cid = f"hist-find_particles-p{i}"
                rec = blank_candidate(task=task, algorithm_version="refined-full-01-param-repair", candidate_id=cid, parent_id=last_ok if i == 1 else "hist-find_particles-p1", iteration=i,
                                      model_id=r["model_id"], prompt=r["sent_prompt"], input_tokens=r["usage"]["prompt_tokens"], output_tokens=r["usage"]["completion_tokens"],
                                      estimated_cost_usd=r["estimated_usd"], evidence_kind="historical", status="evaluated", success_rate=ev["success_rate"],
                                      clean_success_rate=ev["clean_rate"], official_score=ev["score"], simulator_time_s=fp[0]["seconds"],
                                      failure_reason=f"F1 {fp[0]['f1']:.3f} < 0.60 on seed 4 (found {fp[0]['found']}, matched {fp[0]['matched']}, true {fp[0]['true']})",
                                      acceptance="not_promoted_by_current_rule" if not fp[0]["ok"] else "promoted",
                                      authorship="llm-chosen bounded parameters inside human-written adapter", evaluations=[ev],
                                      human_intervention="bounded ranges and context text human-written",
                                      notes=f"settings {r['answer']}; recorded history marks this attempt accepted={hist[i - 1]['accepted']} only because faster control tasks broke a tie; particle detection still failed so it was excluded from the frozen export",
                                      diagnoses=diagnosis.diagnose_run(task, fp[0]))
                out.append(rec)
                calls.append(dict(call_id=r.get("ledger_id"), source="refined_factory/full-01/repair", task=task, candidate_id=cid, purpose="parameter_repair",
                                  model_id=r["model_id"], input_tokens=r["usage"]["prompt_tokens"], output_tokens=r["usage"]["completion_tokens"],
                                  estimated_cost_usd=r["estimated_usd"], ledger_id=r.get("ledger_id"), stop_reason=r.get("stop_reason")))
    # ---- non-LLM refinements that produced the frozen Refined skills (recorded so lineage is honest)
    st = _j(REF / "full-01" / "probe.json")["tasks"]["find_particles"]["runs"][0]
    reg = _j(REF / "full-01" / "aligned.json")["tasks"]["find_particles"]["runs"][0]
    out.append(blank_candidate(task="find_particles", algorithm_version="refined-registered", candidate_id="hist-find_particles-h1", parent_id="hist-find_particles-p2", iteration=1,
                               evidence_kind="historical", status="evaluated", acceptance="promoted", authorship="HUMAN-engineered reference registration (alignment.txt) plus the LLM-chosen scale from p1",
                               human_intervention="yes: registration step written by the team (see experiments/refined_factory/alignment.txt)", success_rate=1.0 if reg["ok"] else 0.0,
                               clean_success_rate=1.0 if reg["ok"] and not reg["error"] else 0.0, official_score=None, simulator_time_s=reg["seconds"],
                               failure_reason=None, evaluations=[_eval_block("dev (seed 4 only)", [4], [reg], "full-01/aligned.json")],
                               notes=f"seed 4 F1 {st['f1']:.3f} before registration -> {reg['f1']:.3f} after (single development seed)"))
    return out, calls


# ----------------------------------------------------------------------------------------- pilot (dashboard evidence)
def pilot_candidate():
    ev = _j(PILOT)["height_repair_pilot"]
    r1, b = ev["retry1"], ev["baseline"]
    runs = r1["height"]["runs"]
    cand = blank_candidate(task="eucentric_height", algorithm_version="height-repair-pilot", candidate_id="pilot-eucentric_height-retry1", parent_id="pilot-eucentric_height-baseline",
                           iteration=1, model_id=r1["model_id"], prompt=r1["sent_prompt"], input_tokens=r1["usage"]["prompt_tokens"], output_tokens=r1["usage"]["completion_tokens"],
                           estimated_cost_usd=r1["estimated_usd"], evidence_kind="historical", status="evaluated", acceptance="recorded_pilot",
                           success_rate=r1["height"]["success_rate"], clean_success_rate=sum(1 for r in runs if r["ok"] and not r["error"]) / len(runs), official_score=r1["height"]["score"],
                           simulator_time_s=sum(r["seconds"] for r in runs), authorship="LLM chose 2 bounded retry settings; adapter and guardrails human-written",
                           human_intervention="yes: human-written adapter, guardrails and allowed value sets", failure_reason=None,
                           evaluations=[_eval_block("dev (seeds 4-6, autofocus then height)", [4, 5, 6], runs, "experiments/pilot/dashboard_evidence.json")],
                           notes=f"answer {r1['answer']} = [tilt_mrad, defocus_um]; not the source of the V4 scores")
    base = blank_candidate(task="eucentric_height", algorithm_version="height-repair-pilot", candidate_id="pilot-eucentric_height-baseline", parent_id=None, iteration=0, evidence_kind="historical",
                           status="evaluated", acceptance="baseline", success_rate=b["height"]["success_rate"],
                           clean_success_rate=sum(1 for r in b["height"]["runs"] if r["ok"] and not r["error"]) / 3, official_score=b["height"]["score"],
                           simulator_time_s=sum(r["seconds"] for r in b["height"]["runs"]), authorship="team-engineered baseline controller", human_intervention="n/a",
                           failure_reason="ValueError('No reliable initial parallax') on seed 6; residual 0.5425 um",
                           diagnoses=diagnosis.diagnose_run("eucentric_height", b["height"]["runs"][2]),
                           evaluations=[_eval_block("dev (seeds 4-6, autofocus then height)", [4, 5, 6], b["height"]["runs"], "experiments/pilot/dashboard_evidence.json")])
    call = dict(call_id="pilot-1", source="pilot (dashboard evidence)", task="eucentric_height", candidate_id=cand["candidate_id"], purpose="bounded_retry_setting", model_id=r1["model_id"],
                input_tokens=r1["usage"]["prompt_tokens"], output_tokens=r1["usage"]["completion_tokens"], estimated_cost_usd=r1["estimated_usd"], ledger_id=None, stop_reason=None)
    return [base, cand], [call]


# ----------------------------------------------------------------------------------------- Control V4 sessions
def control_v4_candidates():
    rows = list(csv.DictReader(open(V4_SRC / "per_seed_results.csv")))
    order = {s["session"]: i for i, s in enumerate(_j(V4 / "configurations" / "run_index.json"))}
    valid = [r for r in rows if r["status"] == "valid"]
    valid.sort(key=lambda r: (order.get(r["session"], 1e9), r["task"], int(r["seed"])))
    by = defaultdict(list)
    for r in valid:
        by[(r["task"], r["sha256"])].append(r)
    cands = []
    for (task, sha), rs in sorted(by.items()):
        seen, uniq = set(), []
        for r in rs:
            if int(r["seed"]) not in seen:
                seen.add(int(r["seed"])); uniq.append(r)
        runs = [dict(seed=int(r["seed"]), ok=r["official"] == "True", seconds=float(r["seconds"]), error=r["error"] or None) for r in uniq]
        s = summarize_runs(runs)
        sessions = sorted({r["session"] for r in rs}, key=lambda x: order.get(x, 1e9))
        acq = [float(r["acquisitions"]) for r in uniq if r["acquisitions"] != ""]
        label = rs[0]["source"]
        fails = sorted({r["failure_type"] for r in uniq if r["failure_type"]})
        evs = []
        for sess in sessions:
            sr = [r for r in rs if r["session"] == sess]
            evs.append(_eval_block(f"session {sess}", [int(r["seed"]) for r in sr], [dict(ok=r["official"] == "True", seconds=float(r["seconds"]), error=r["error"] or None) for r in sr], f"experiments/control_v4/raw/{sess}.json"))
        cands.append(blank_candidate(
            task=task, algorithm_version="control-v4-package", candidate_id=f"v4-{task}-{sha[:8]}", parent_id=None, iteration=None, source_hash=sha, evidence_kind="historical",
            status="evaluated", success_rate=s["success_rate"], clean_success_rate=s["clean_rate"], official_score=s["score"], simulator_time_s=sum(x["seconds"] for x in runs),
            camera_acquisitions=sum(acq) if acq else None, failure_reason=", ".join(fails) or None, acceptance="integrated_v4" if label.startswith("integrated_skills") else ("baseline" if label.startswith("original") else "candidate_evaluated"),
            authorship="team-engineered Control V4 (LLM involvement not recorded in the package)", human_intervention="unknown", source=None,
            evaluations=evs, notes=f"label {label}; {s['n']} unique seeds from {len(rs)} recorded seed-runs over {len(sessions)} valid sessions (repeats counted once; first session per seed). Parent/lineage not recorded in the package -> null"))
    return cands


# ----------------------------------------------------------------------------------------- build everything
def _csv(path: Path, rows: list[dict], cols: list[str]):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r.get(c) is None else (f"{r[c]:.6g}" if isinstance(r.get(c), float) else r.get(c)) for c in cols])


def failure_rows():
    """Diagnose every non-clean run (and thin-margin pass) in the recorded official result files, de-duplicated per (task, source hash, seed)."""
    rows, seen = [], set()
    ri = _j(V4 / "configurations" / "run_index.json")
    for s in ri:
        if s["status"] != "valid":
            continue
        raw = _j(V4 / "raw" / f"{s['session']}.json")
        for task, blk in raw["official"]["tasks"].items():
            sha = raw["sources"][task][1]
            for r in blk["runs"]:
                key = (task, sha, r["seed"])
                if key in seen:
                    continue
                seen.add(key)
                for d in diagnosis.diagnose_run(task, r):
                    rows.append(dict(source="control_v4", session=s["session"], task=task, candidate=f"v4-{task}-{sha[:8]}", seed=r["seed"], code=d["code"], category=d["category"],
                                     official_pass=r["ok"], clean_pass=bool(r["ok"] and not r["error"]), error=r["error"], confidence=d["confidence"], auto_repair=d["automatic_repair_appropriate"], diag_source=d["source"]))
    for name in ("validation-201", "validation-204", "dev", "probe", "aligned", "registered"):
        p = REF / "full-01" / f"{name}.json"
        if not p.exists():
            continue
        for task, blk in _j(p)["tasks"].items():
            for r in blk["runs"]:
                for d in diagnosis.diagnose_run(task, r):
                    rows.append(dict(source="refined", session=name, task=task, candidate=f"refined-{name}", seed=r["seed"], code=d["code"], category=d["category"],
                                     official_pass=r["ok"], clean_pass=bool(r["ok"] and not r["error"]), error=r["error"], confidence=d["confidence"], auto_repair=d["automatic_repair_appropriate"], diag_source=d["source"]))
    return rows


def build(out: Path | None = None) -> dict:
    out = Path(out or ROOT / "results")
    out.mkdir(parents=True, exist_ok=True)
    ref, calls, = refined_candidates()
    pil, pcalls = pilot_candidate()
    v4 = control_v4_candidates()
    cands = ref + pil + v4
    calls = calls + pcalls
    for c in cands:
        c.setdefault("evaluations", None)
        c.pop("created", None)

    # ---- model_usage.csv
    for k in calls:
        k["total_tokens"] = (k["input_tokens"] or 0) + (k["output_tokens"] or 0)
        k["measured_cost_usd"] = None
        k["cost_basis"] = COST_BASIS
    _csv(out / "model_usage.csv", calls, ["call_id", "source", "task", "candidate_id", "purpose", "model_id", "input_tokens", "output_tokens", "total_tokens", "estimated_cost_usd", "measured_cost_usd", "stop_reason", "cost_basis"])

    # ---- per_task_summary.csv
    trials = list(csv.DictReader(open(EXP / "refined_factory" / "trials.csv")))
    v4_int = {t: [] for t in TASKS}
    for g in ("group_1", "group_4", "group_7", "group_10"):
        raw = _j(V4 / "raw" / f"{g}.json")
        for t, b in raw["official"]["tasks"].items():
            v4_int[t] += b["runs"]
    val204 = _j(REF / "full-01" / "validation-204.json")
    rows = []
    for t in TASKS:
        mine = [c for c in ref if c["task"] == t and c["input_tokens"] is not None]
        kern = [c for c in mine if "-p" not in c["candidate_id"]]
        cl = [k for k in calls if k["task"] == t and k["source"].startswith("refined")]
        ts = summarize_runs(v4_int[t])
        v = val204["tasks"][t]
        rows.append(dict(task=t, llm_drafts=len(kern), llm_calls=len(cl), input_tokens=sum(k["input_tokens"] for k in cl), output_tokens=sum(k["output_tokens"] for k in cl),
                         total_tokens=sum(k["total_tokens"] for k in cl), estimated_cost_usd=sum(k["estimated_cost_usd"] for k in cl),
                         refined_dev_twin_time_s=round(sum(float(r["seconds"]) for r in trials if r["task"] == t and r["run"] in DEV_RUNSETS), 1),
                         refined_validation_204_official=f"{sum(1 for r in v['runs'] if r['ok'])}/{len(v['runs'])}", refined_validation_204_clean=f"{sum(1 for r in v['runs'] if r['ok'] and not r['error'])}/{len(v['runs'])}",
                         refined_validation_204_score=v["score"], v4_integrated_official=f"{ts['official_passes']}/{ts['n']}", v4_integrated_clean=f"{ts['clean_passes']}/{ts['n']}",
                         v4_integrated_mean_seconds=ts["mean_seconds"], v4_integrated_task_score=ts["score"],
                         final_skill_provenance=__import__("factory.exporter", fromlist=["PROVENANCE"]).PROVENANCE[t]))
    _csv(out / "per_task_summary.csv", rows, list(rows[0]))

    # ---- candidate_comparison.csv
    cols = ["task", "candidate_id", "parent_id", "evidence_kind", "authorship", "algorithm_version", "status", "acceptance", "n_unique_seed_trials", "success_rate", "clean_success_rate", "official_score",
            "simulator_time_s", "camera_acquisitions", "input_tokens", "output_tokens", "estimated_cost_usd", "measured_cost_usd", "failure_reason", "human_intervention", "source_hash"]
    crow = []
    for c in cands:
        e = (c["evaluations"] or [None])[0]
        seeds = {sd for x in (c["evaluations"] or []) for sd in x["seeds"]}
        crow.append(dict(c, n_unique_seed_trials=len(seeds) or None, source_hash=(c["source_hash"] or "")[:16] or None))
    _csv(out / "candidate_comparison.csv", crow, cols)

    # ---- failure_summary.csv
    fr = failure_rows()
    agg = defaultdict(lambda: dict(count=0, official_pass=0, seeds=set()))
    for r in fr:
        k = (r["source"], r["task"], r["code"], r["category"])
        a = agg[k]; a["count"] += 1; a["official_pass"] += bool(r["official_pass"]); a["seeds"].add(r["seed"])
    # factory-stage rejections of recorded model drafts
    for c in ref:
        if c["status"] in ("rejected_oracle", "rejected_validation", "parse_error"):
            for d in c["diagnoses"] or []:
                k = ("refined_llm_drafts", c["task"], d["code"], d["category"]); agg[k]["count"] += 1; agg[k]["seeds"].add(None)
    srows = [dict(source=k[0], task=k[1], code=k[2], category=k[3], count=v["count"], of_which_official_pass_with_exception_or_narrow_margin=v["official_pass"],
                  distinct_seeds=len([s for s in v["seeds"] if s is not None]) or None) for k, v in sorted(agg.items())]
    _csv(out / "failure_summary.csv", srows, ["source", "task", "code", "category", "count", "of_which_official_pass_with_exception_or_narrow_margin", "distinct_seeds"])
    dump_json(fr, out / "failure_diagnoses_detail.json")

    # ---- repair_history.json
    byid = {c["candidate_id"]: c for c in cands}
    rh = []
    for c in ref + pil:
        if c["parent_id"] and c["parent_id"] in byid:
            p = byid[c["parent_id"]]
            rh.append(dict(task=c["task"], repair_id=f"{p['candidate_id']}->{c['candidate_id']}", trigger=dict(parent=p["candidate_id"], parent_status=p["status"], parent_failure=p["failure_reason"],
                           parent_diagnosis_codes=sorted({d["code"] for d in (p["diagnoses"] or [])})), actor="LLM (" + str(c["model_id"]) + ")" if c["model_id"] else "human/team",
                           human_intervention=c["human_intervention"], outcome=dict(status=c["status"], acceptance=c["acceptance"], success_rate=c["success_rate"], official_score=c["official_score"], failure_reason=c["failure_reason"]),
                           tokens=dict(input=c["input_tokens"], output=c["output_tokens"]), estimated_cost_usd=c["estimated_cost_usd"], evidence_kind=c["evidence_kind"]))
    rh.append(dict(task="eucentric_height", repair_id="v4-E2-height", trigger=dict(parent="original/eucentric_height.py", parent_failure="No reliable initial parallax, seed 6 residual +0.54285 um (V4 FAILURE_ANALYSIS.md)"),
                   actor="human/team (Control V4)", human_intervention="yes", outcome=dict(status="evaluated", note="combined-run seed 6 residual +0.54285 -> +0.01094 um (E2)"), evidence_kind="historical"))
    dump_json(dict(schema="parallax-repair-history/1", cost_basis=COST_BASIS, repairs=rh), out / "repair_history.json")

    # ---- candidate_lineage.json
    nodes = {c["candidate_id"]: dict(task=c["task"], parent=c["parent_id"], iteration=c["iteration"], status=c["status"], acceptance=c["acceptance"], source_hash=(c["source_hash"] or "")[:12] or None,
                                    official_score=c["official_score"], authorship=c["authorship"]) for c in cands}
    dump_json(dict(schema="parallax-lineage/1", note="parent=null means 'no recorded parent' (root or unknown), not 'no ancestor'", nodes=nodes,
                   edges=[dict(parent=c["parent_id"], child=c["candidate_id"]) for c in cands if c["parent_id"]]), out / "candidate_lineage.json")

    # ---- experiment_history.json
    tot_tokens = sum(k["total_tokens"] for k in calls if k["source"].startswith("refined"))
    dump_json(dict(schema="parallax-experiment-history/1", cost_basis=COST_BASIS,
                   provenance=dict(refined_factory="experiments/refined_factory/records", control_v4="experiments/control_v4", pilot="experiments/pilot/dashboard_evidence.json"),
                   dedup_policy="Per-candidate statistics use the first valid session per (task, source hash, seed); repeats remain listed under 'evaluations'. observer_invalid sessions are excluded.",
                   unknown_policy="Unrecorded values are null (never 0).",
                   counts=dict(candidates=len(cands), llm_candidates=len([c for c in cands if c["model_id"]]), model_calls=len(calls), refined_calls=len([k for k in calls if k["source"].startswith("refined")]),
                               refined_total_tokens=tot_tokens, refined_estimated_usd=round(sum(k["estimated_cost_usd"] for k in calls if k["source"].startswith("refined")), 6)),
                   model_calls=calls, candidates=cands), out / "experiment_history.json")
    return dict(candidates=len(cands), calls=len(calls), refined_tokens=tot_tokens, failure_rows=len(fr))
