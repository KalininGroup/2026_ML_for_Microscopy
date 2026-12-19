"""Research-agent loop for B2 (one model) and B3 (model chosen per task).

python -m agent.loop --variant b2                 all remaining tries (budget in experiment_spec.yaml)
python -m agent.loop --variant b2 --tries-now 1   only the next try (test mode; it counts as a normal try)

B2 and B3 run exactly this code, prompt, tools and budget. The only difference is models_for():
B2 uses the strongest model (Fable 5.2) for every step. B3 uses the same Fable 5.2 to plan, Opus 5.5 to write
the code and Haiku 5.5 to summarise and write search queries: same planning quality, lower cost?

One try = summarise results so far -> search papers -> plan ONE change -> write config.yaml + model.py for it
-> train it (separate process, frozen steelseg.train, train/val only) -> keep it if val mIoU beats the
best so far, else go back to the best files. Stops early when the cost cap is reached.
Every step is logged: logs/<variant>/llm_calls.jsonl, runs.jsonl, decisions.jsonl.
Re-running continues after the last finished try (e.g. after a Colab disconnect)."""
import argparse
import json
import shutil
import time

from . import literature, llm, sandbox
from steelseg import logs
from steelseg.spec import ROOT, load_spec

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "hypothesis": {"type": "string"}, "reason": {"type": "string"},
        "source": {"type": "string", "description": "paper title + DOI"},
        "change": {"type": "string", "description": "exact description of the ONE change, precise enough to implement"},
    },
    "required": ["hypothesis", "reason", "source", "change"],
    "additionalProperties": False,
}
CODE_SCHEMA = {
    "type": "object",
    "properties": {"config_yaml": {"type": "string"}, "model_py": {"type": "string"}},
    "required": ["config_yaml", "model_py"],
    "additionalProperties": False,
}
QUERY_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                "required": ["queries"], "additionalProperties": False}


def models_for(variant, spec):
    """Which model does which job. B2: always the same. B3: cheap for summary/search, planner, coder."""
    if variant == "b2":
        m = spec["llm"]["b2"]
        return {"summary": m, "search": m, "plan": m, "code": m}
    m = spec["llm"]["b3"]
    return {"summary": m["cheap"], "search": m["cheap"], "plan": m["planner"], "code": m["coder"]}


def history(variant):
    """Earlier tries as the agent sees them (validation results only, never test)."""
    runs = logs.read(variant, "runs.jsonl")  # B0's run comes from the v-freeze commit
    keep = ["try_no", "hypothesis", "status", "val", "train_minutes", "stopped_by", "error"]
    return [{k: r.get(k) for k in keep} for r in runs if r["variant"] == variant and not str(r.get("tag", "")).startswith("final")]


def tries_done(variant):
    return sum(1 for d in logs.read(variant, "decisions.jsonl") if d.get("status") not in ("stopped", "agent_error"))


def best_val(variant):
    """Best validation mIoU so far: B0 is the bar for the first try."""
    return max((h["val"]["miou"] for h in history("b0") + history(variant) if h.get("val")), default=-1)


def one_try(variant, t, spec, who, work, system):
    b = spec["budget"]
    t0, cost0 = time.time(), llm.spent(variant)
    hist = json.dumps(history(variant), indent=1)
    files = f"config.yaml:\n{(work / 'config.yaml').read_text()}\n\nmodel.py:\n{(work / 'model.py').read_text()}"
    summary = llm.call(variant, t, "summary", who["summary"]["model"], who["summary"]["effort"], system,
                       f"B0 baseline (starting point):\n{json.dumps(history('b0'), indent=1)}\n\n"
                       f"Your previous tries:\n{hist}\n\nCurrent (best) files:\n{files}\n\n"
                       "In under 150 words: what worked, what failed, and what is the biggest remaining weakness?")
    queries = llm.call(variant, t, "search_queries", who["search"]["model"], who["search"]["effort"], system,
                       f"Analysis:\n{summary}\n\nGive 2 short paper-search queries that could help with the next change.",
                       QUERY_SCHEMA)["queries"][:2]
    papers = []
    for q in queries:
        try:
            papers += literature.search(q)
        except Exception as e:  # paper search down: continue without papers, but say so
            print(f"paper search failed for {q!r}: {e}")
    plan = llm.call(variant, t, "plan", who["plan"]["model"], who["plan"]["effort"], system,
                    f"Try {t} of {b['tries']}.\nAnalysis:\n{summary}\n\nB0 baseline:\n{json.dumps(history('b0'), indent=1)}\n\n"
                    f"Your previous tries:\n{hist}\n\nPapers found:\n{json.dumps(papers, indent=1)}\n\n"
                    f"Current (best) files:\n{files}\n\n"
                    "Propose ONE change: hypothesis, reason, source, and a precise description of the change. "
                    "Do not write the code yet.", PLAN_SCHEMA)
    code = llm.call(variant, t, "write_code", who["code"]["model"], who["code"]["effort"], system,
                    f"Implement exactly this change, nothing else.\nChange: {plan['change']}\n"
                    f"Hypothesis: {plan['hypothesis']}\n\nCurrent (best) files:\n{files}\n\n"
                    "Return the complete new config.yaml and model.py.", CODE_SCHEMA)
    best_before = best_val(variant)
    snapshot = work.parent / f"workspace_try{t}"
    shutil.copytree(work, snapshot, dirs_exist_ok=True)  # the files before this try (= best so far)
    (work / "config.yaml").write_text(code["config_yaml"])
    (work / "model.py").write_text(code["model_py"])
    res = sandbox.run_try(variant, work, t, plan["hypothesis"], plan["reason"], plan["source"], b["max_minutes_per_try"])
    val = res.get("val") or {}
    kept = res.get("status") == "ok" and val.get("miou", -1) > best_before
    if not kept:  # discard the change, go back to the best files so far
        shutil.copytree(snapshot, work, dirs_exist_ok=True)
    logs.append(variant, "decisions.jsonl", dict(
        variant=variant, try_no=t, run_id=res.get("run_id"), status=res.get("status"), kept=kept,
        hypothesis=plan["hypothesis"], reason=plan["reason"], source=plan["source"], change=plan["change"],
        search_queries=queries, papers=[f"{p.get('title')} ({p.get('doi')})" for p in papers],
        val_miou=val.get("miou"), val_frac_err_pp=val.get("frac_err_pp_mae"), best_miou_before=best_before,
        models={k: v["model"] for k, v in who.items()},
        llm_cost_usd=round(llm.spent(variant) - cost0, 4), try_minutes=round((time.time() - t0) / 60, 2)))
    print(f"try {t}: {res.get('status')}  val mIoU={val.get('miou')}  best before={best_before:.4f}  kept={kept}")


def main(variant, tries_now=None):
    spec = load_spec()
    b = spec["budget"]
    who = models_for(variant, spec)
    work = ROOT / f"variants/{variant}_agent/workspace"
    if not work.exists():
        shutil.copytree(ROOT / spec["b0"]["variant_dir"], work)
    system = (ROOT / "agent/prompts/system.md").read_text().format(
        max_epochs=b["max_epochs"], max_minutes=b["max_minutes_per_try"], tries=b["tries"])
    first = tries_done(variant) + 1
    last = b["tries"] if tries_now is None else min(b["tries"], first + tries_now - 1)
    if first > b["tries"]:
        print(f"{variant}: all {b['tries']} tries done.")
    for t in range(first, last + 1):
        try:
            llm.check_budget(variant, spec["llm"])
            one_try(variant, t, spec, who, work, system)
        except llm.Refused as e:  # the model declined: a failed try, like a crash. Files stay at the best version.
            logs.append(variant, "decisions.jsonl", dict(variant=variant, try_no=t, status="refused", kept=False,
                                                         error=str(e)[-2000:]))
            print(f"try {t}: refused ({e}); counted as a failed try, going on")
        except llm.BudgetExceeded as e:
            logs.append(variant, "decisions.jsonl", dict(variant=variant, try_no=t, status="stopped", reason=str(e)))
            print(f"STOP before try {t}: {e}")
            return
        except Exception as e:  # API down, refusal, bad answer: stop, do not count the try. Re-run continues here.
            logs.append(variant, "decisions.jsonl", dict(variant=variant, try_no=t, status="agent_error", error=repr(e)[-2000:]))
            print(f"STOP in try {t} (agent error, try not counted): {e!r}")
            raise


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--variant", required=True, choices=["b2", "b3"])
    a.add_argument("--tries-now", type=int, default=None, help="run at most this many tries now (test mode: 1)")
    args = a.parse_args()
    main(args.variant, args.tries_now)
