"""Controlled autonomy ablation (arms B-E) with persistent accounting. LIVE: paid model calls + twin time.

Common conditions for every arm: same task, same benchmark profile, same dev seeds, same adapter, same oracle, same model,
same max_tokens; arms differ ONLY in the factory features switched on:
  B  one-shot generation           feedback=none,      1 iteration
  C  + raw execution feedback       feedback=raw,       N iterations
  D  + structured diagnosis/repair  feedback=diagnosis, N iterations, LLM hypothesis ranking
  E  full factory                   D + scientific proposal + regression gate (seeds 41-43) + deterministic selection
Arm A (human-engineered baseline) is the release skill evaluated on the same seeds (no model call).
Budgets: per-arm and global caps, enforced by one persistent SQLite ledger (results/ablation/<name>/ledger.sqlite3) that
survives interruption; re-running resumes and never double-spends. Pilot defaults are deliberately small.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config
from .config import Budget, ROOT, dump_json

PILOT = dict(task="eucentric_height", iterations=3, arm_cap_usd=0.25, total_cap_usd=1.00, seeds=(1, 2, 3), regression=(41, 42, 43))
ARMS = {
    "B": dict(feedback="none", iterations=1, propose=False, llm_diagnosis=False, regression=False),
    "C": dict(feedback="raw", propose=False, llm_diagnosis=False, regression=False),
    "D": dict(feedback="diagnosis", propose=False, llm_diagnosis=True, regression=False),
    "E": dict(feedback="diagnosis", propose=True, llm_diagnosis=True, regression=True),
}


def plan(task, arms, iterations, arm_cap, total_cap, seeds, profile, name):
    return dict(name=name, task=task, arms=list(arms), iterations=iterations, arm_cap_usd=arm_cap, total_cap_usd=total_cap, seeds=list(seeds),
                profile=config.active_profile(profile), model=config.DEFAULT_MODEL,
                worst_case_usd=round(min(total_cap, arm_cap * len([x for x in arms if x != "A"])), 2))


def run(task=PILOT["task"], arms=("A", "B", "C", "D", "E"), iterations=PILOT["iterations"], arm_cap=PILOT["arm_cap_usd"], total_cap=PILOT["total_cap_usd"],
        seeds=PILOT["seeds"], profile=None, name="pilot", model=config.DEFAULT_MODEL, log=print) -> dict:
    from .budget import CostLedger
    from .loop import Factory
    from .providers import AnthropicProvider
    from .scoring import summarize_runs
    from .simulator import EdmoreBackend
    profile = config.active_profile(profile)
    seeds = config.check_seeds(seeds, "dev")
    base = ROOT / "results" / "ablation" / name
    base.mkdir(parents=True, exist_ok=True)
    p = plan(task, arms, iterations, arm_cap, total_cap, seeds, profile, name)
    dump_json(p, base / "plan.json")
    gl = CostLedger(base / "ledger.sqlite3", total_cap)        # GLOBAL ledger: caps the whole ablation
    be = EdmoreBackend(profile=profile)
    if be.problems():
        raise RuntimeError("; ".join(be.problems()))
    summary = json.loads((base / "summary.json").read_text()) if (base / "summary.json").exists() else {}
    for arm in arms:
        if summary.get(arm, {}).get("done"):
            log(f"[ablation] arm {arm} already complete (resume)"); continue
        t0 = time.time()
        if arm == "A":
            res = be.run(ROOT / "skills", [task], seeds)
            s = summarize_runs(res["tasks"][task]["runs"])
            summary[arm] = dict(done=True, llm_calls=0, input_tokens=0, output_tokens=0, est_cost_usd=0.0, official_score=s["score"],
                                success_rate=s["success_rate"], clean_rate=s["clean_rate"], simulator_time_s=sum(r["seconds"] for r in res["tasks"][task]["runs"]),
                                acquisitions=sum((res.get("acquisitions") or {}).get(task) or []) or None, wall_s=round(time.time() - t0, 1), human_interventions=0,
                                note="release skill (human-engineered), no model call")
            dump_json(summary, base / "summary.json"); continue
        cfg = ARMS[arm]
        remaining = total_cap - gl.spent()
        cap = max(0.0, min(arm_cap, remaining))
        if cap <= 0:
            summary[arm] = dict(done=False, note="global budget exhausted before this arm"); break
        run_dir = base / arm
        ledger = CostLedger(run_dir / "ledger.sqlite3", cap)
        prov = _Shared(AnthropicProvider(model, ledger), gl)
        fac = Factory(run_dir, prov, be, Budget(max_iterations=cfg.get("iterations", iterations), max_cost_usd=cap, patience=iterations, max_repeats=2),
                      dev_seeds=seeds, regression_seeds=PILOT["regression"] if cfg["regression"] else [], ledger=ledger, feedback=cfg["feedback"],
                      profile=profile, propose=cfg["propose"], llm_diagnosis=cfg["llm_diagnosis"], algorithm_version=f"ablation-{name}-{arm}")
        out = fac.run_task(task, "generate")
        cands = fac.memory.for_task(task)
        ev = [c for c in cands if c["status"] == "evaluated"]
        best = max(ev, key=lambda c: (c["clean_success_rate"] or 0, c["official_score"] or 0), default=None)
        summary[arm] = dict(done=True, stop_reason=out["stop_reason"], candidates=len(cands), iterations=fac.state["tasks"][task]["monitor"].get("iterations"),
                            first_generation_valid=bool(cands and cands[0]["status"] == "evaluated"),
                            invalid_sources=sum(1 for c in cands if c["status"] in ("parse_error", "rejected_validation", "rejected_oracle")),
                            duplicates=sum(1 for c in cands if c["status"] == "duplicate"),
                            repaired=bool(best and cands and cands[0] is not best and (best["clean_success_rate"] or 0) == 1.0),
                            llm_calls=prov.calls, input_tokens=prov.tin, output_tokens=prov.tout, est_cost_usd=round(ledger.spent(), 6),
                            simulator_time_s=sum(c["simulator_time_s"] or 0 for c in cands), acquisitions=sum(c["camera_acquisitions"] or 0 for c in cands) or None,
                            official_score=best["official_score"] if best else None, clean_rate=best["clean_success_rate"] if best else None,
                            selected=fac.state["selected"].get(task), wall_s=round(time.time() - t0, 1), human_interventions=0)
        dump_json(summary, base / "summary.json")
        log(f"[ablation] {arm}: {json.dumps(summary[arm], default=str)[:300]}")
    return dict(plan=p, summary=summary, total_est_cost_usd=round(gl.spent(), 6))


class _Shared:
    """Wrap a provider so that every call is ALSO reserved/settled in the global ablation ledger and counted."""
    def __init__(self, inner, global_ledger):
        self.inner, self.gl, self.calls, self.tin, self.tout = inner, global_ledger, 0, 0, 0
        self.name, self.model = inner.name, inner.model

    def complete(self, prompt, **kw):
        from .budget import BudgetExceeded, estimate_usd
        worst = estimate_usd(len(prompt) // 3, kw.get("max_tokens", 2400))
        uid = self.gl.reserve(worst, kw.get("purpose", "?"), self.model)      # raises BudgetExceeded when the global cap is hit
        try:
            c = self.inner.complete(prompt, **kw)
        except BaseException:
            self.gl.void(uid)
            raise
        self.gl.settle(uid, c.input_tokens or 0, c.output_tokens or 0, estimate_usd(c.input_tokens or 0, c.output_tokens or 0))
        self.calls += 1; self.tin += c.input_tokens or 0; self.tout += c.output_tokens or 0
        return c
