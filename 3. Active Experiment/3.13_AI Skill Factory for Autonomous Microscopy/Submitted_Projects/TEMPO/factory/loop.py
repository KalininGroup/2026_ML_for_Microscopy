"""Factory orchestration:

 task spec -> LLM kernel generation -> parse -> de-duplicate -> static validation -> sandbox oracle -> compose into trusted
 adapter -> simulator run (official grader) -> measurement -> diagnosis -> LLM-guided repair -> deterministic promotion ->
 regression test -> selection -> (export). Every step is checkpointed and logged.
"""
from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from pathlib import Path

from . import __version__, config, diagnosis, knowledge, prompts
from .adapters import compose, extract_kernel
from .budget import BudgetExceeded, CostLedger, StopMonitor
from .config import Budget, ROOT, dump_json
from .memory import ExperimentMemory, blank_candidate
from .parsing import ParseError, canonical_hash, extract_code, source_hash
from .promotion import promote, regression_ok
from .providers import ModelProvider
from .sandbox import check_kernel
from .scoring import summarize_runs
from .simulator import BackendError, SimulatorBackend
from .specs import SPECS


class Factory:
    def __init__(self, run_dir: Path, provider: ModelProvider | None, backend: SimulatorBackend | None, budget: Budget | None = None,
                 base_skills: Path | None = None, dev_seeds=config.DEFAULT_DEV_SEEDS, regression_seeds=config.DEFAULT_REGRESSION_SEEDS,
                 ledger: CostLedger | None = None, log=print, algorithm_version: str = f"factory-{__version__}",
                 feedback: str = "diagnosis", optimize: bool = False, profile: str | None = None,
                 propose: bool = False, llm_diagnosis: bool = False):
        self.run_dir = Path(run_dir)
        self.provider, self.backend, self.budget = provider, backend, budget or Budget()
        self.base = Path(base_skills or ROOT / "skills")
        self.dev_seeds = config.check_seeds(dev_seeds, "dev")
        self.reg_seeds = config.check_seeds(regression_seeds, "dev") if regression_seeds else []
        self.ledger, self.log, self.version = ledger, log, algorithm_version
        self.feedback_mode = feedback            # diagnosis | raw | none  (ablation arms C/D/E)
        self.optimize = optimize
        self.profile = config.active_profile(profile)   # benchmark profile: oracle constants + upstream revision
        self.propose = propose                           # scientific proposal call before a fresh generation
        self.llm_diagnosis = llm_diagnosis               # model ranks diagnosis hypotheses of a real failed record
        self.adapters: dict[str, str] = {}      # optional per-task adapter override (used by replay)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.memory = ExperimentMemory(self.run_dir / "memory.json")
        self.state_path = self.run_dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"tasks": {}, "selected": {}}
        if not (self.run_dir / "manifest.json").exists():
            dump_json(self._manifest(), self.run_dir / "manifest.json")

    # ------------------------------------------------------------------ logging / state
    def _manifest(self):
        return dict(factory_version=__version__, python=sys.version.split()[0], platform=platform.platform(),
                    provider=getattr(self.provider, "name", None), model=getattr(self.provider, "model", None),
                    backend=type(self.backend).__name__ if self.backend else None, evidence_kind=getattr(self.backend, "evidence_kind", None),
                    budget=self.budget.to_dict(), dev_seeds=list(self.dev_seeds), regression_seeds=list(self.reg_seeds),
                    base_skills=(str(self.base.resolve().relative_to(ROOT)) if self.base.resolve().is_relative_to(ROOT) else self.base.name), feedback_mode=self.feedback_mode, profile=self.profile,
                    profile_commits={k: config.PROFILES[self.profile][k] for k in ("MLM3_Challenges", "EDMORE")},
                    propose=self.propose, llm_diagnosis=self.llm_diagnosis, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    seed_policy=dict(dev="1-60", validation="201-220", final_forbidden="1001-1020"))

    def event(self, kind, **kw):
        with (self.run_dir / "events.jsonl").open("a") as f:
            f.write(json.dumps(dict(t=time.time(), kind=kind, **kw), default=str) + "\n")

    def _save_state(self):
        dump_json(self.state, self.state_path)

    def spent(self) -> float:
        if self.ledger:
            return self.ledger.spent()
        return sum(c.get("estimated_cost_usd") or 0.0 for c in self.memory.candidates if c.get("evidence_kind") in ("live", "synthetic"))

    # ------------------------------------------------------------------ staging / evaluation
    def _stage(self, task: str, skill_src: str | None, tag: str) -> Path:
        d = self.run_dir / "stage" / tag
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(self.base, d)
        if skill_src is not None:
            (d / f"{task}.py").write_text(skill_src)
        return d

    def evaluate_folder(self, folder: Path, tasks: list[str], seeds, partition="dev") -> dict:
        if not self.backend:
            raise BackendError("no simulator backend configured")
        return self.backend.run(folder, tasks, list(seeds), partition)

    # ------------------------------------------------------------------ one task
    def run_task(self, task: str, mode: str = "generate", start_source: str | None = None) -> dict:
        spec = SPECS[task]
        ts = self.state["tasks"].setdefault(task, {"monitor": {}, "parent_id": None, "stop_reason": None, "pending_diag": []})
        mon = StopMonitor(self.budget)
        mon.load(ts["monitor"])
        art = self.run_dir / "artifacts"
        baseline_summary = None
        parent = next((c for c in self.memory.candidates if c["candidate_id"] == ts["parent_id"]), None)
        incumbent = self.memory.best(task)

        # repair mode: evaluate the supplied incumbent first so the first diagnosis is grounded in measured failures
        if mode == "repair" and not self.memory.for_task(task):
            src = start_source if start_source is not None else (self.base / f"{task}.py").read_text()
            rec = self._evaluate_candidate(task, extract_kernel(src) or "", src, parent=None, iteration=0, comp=None, prompt=None,
                                           kind="incumbent", mon=None, incumbent=None)
            if rec["status"] == "simulator_unavailable":
                self._save_state()
                return self._finish(task, ts, "simulator_unavailable")
            parent, ts["parent_id"], ts["pending_diag"] = rec, rec["candidate_id"], rec["diagnoses"] or []
            if rec["acceptance"] == "promoted" and not [d for d in ts["pending_diag"] if d["code"] != "NARROW_MARGIN"]:
                self._save_state()
                return self._finish(task, ts, "nothing_to_repair")
            incumbent = self.memory.best(task)

        reason = None
        while True:
            reason = mon.check(self.spent())
            if reason:
                break
            it = mon.iterations + 1
            attempts = self.memory.for_task(task)
            repairable = [d for d in (ts["pending_diag"] or []) if d["automatic_repair_appropriate"] and d["code"] != "NARROW_MARGIN"]
            fresh = parent is None or not (parent.get("source")) or self.feedback_mode == "none"
            if not fresh and not repairable and not self.optimize:
                reason = "no_automatic_repair_appropriate"
                break
            if fresh:
                kind, purpose = "generate", "generate"
                prompt = prompts.generation_prompt(task, [] if self.feedback_mode == "none" else attempts, self.profile)
                if self.propose and self.feedback_mode != "none":
                    proposal = self._propose(task, it)
                    if proposal is None:
                        reason = "max_cost"
                        break
                    if proposal:
                        prompt += ("\nScientific proposal written earlier for this task (follow it where it is numerically sound; "
                                   "the contract above takes precedence):\n" + proposal)
            elif not repairable and self.optimize and incumbent:
                kind, purpose = "optimize", "optimize"
                prompt = prompts.render("optimize.txt", task_title=spec.title, kernel_doc=spec.kernel_doc, source=incumbent["source"] or "",
                                        clean_rate=incumbent["clean_success_rate"], mean_seconds=incumbent["simulator_time_s"], score=incumbent["official_score"],
                                        history=prompts.history_text(attempts))
            else:
                diag = repairable if self.feedback_mode == "diagnosis" else [dict(raw_measurements=ts.get("raw_feedback", "previous candidate failed"))]
                if self.feedback_mode == "diagnosis" and self.llm_diagnosis and parent.get("candidate_id"):
                    diag = self._rank_hypotheses(task, parent, diag, it)
                kind, purpose = "repair", "repair"
                prompt = prompts.repair_prompt(task, parent["source"] or "", diag, attempts, self.profile)
            try:
                comp = self.provider.complete(prompt, max_tokens=3500 if spec.mode == "planner" else 2400, purpose=purpose, key=f"{task}/{it}")
            except BudgetExceeded as e:
                self.event("budget_exceeded", task=task, message=str(e))
                reason = "max_cost"
                break
            except KeyError as e:   # replay provider has no record: never invent one
                self.event("replay_exhausted", task=task, message=str(e))
                reason = "replay_exhausted"
                break
            rec = self._process_completion(task, spec, comp, prompt, kind, parent, it, mon, incumbent)
            if kind == "generate" and getattr(self, "_last_proposal", None):
                rec["proposal"] = self._last_proposal
                self._last_proposal = None
                self.memory.save()
            if rec["status"] == "evaluated":
                parent = rec
                ts["pending_diag"] = rec["diagnoses"] or []
                ts["raw_feedback"] = json.dumps([rec["failure_reason"], rec["success_rate"], rec["official_score"]])
                if rec["acceptance"] == "promoted":
                    incumbent = rec
            elif rec["status"] in ("rejected_validation", "rejected_oracle"):
                parent, ts["pending_diag"] = rec, rec["diagnoses"] or []
                ts["raw_feedback"] = rec["failure_reason"]
            elif rec["status"] == "parse_error":
                ts["pending_diag"] = rec["diagnoses"] or []
            ts["parent_id"] = parent["candidate_id"] if parent else None
            ts["monitor"] = mon.state()
            self._save_state()
            if rec["status"] == "simulator_unavailable":
                reason = "simulator_unavailable"
                break
        return self._finish(task, ts, reason or "stopped", mon)

    def _process_completion(self, task, spec, comp, prompt, kind, parent, it, mon, incumbent):
        cid = self.memory.next_id(task)
        rec = blank_candidate(task=task, algorithm_version=self.version, candidate_id=cid, parent_id=parent["candidate_id"] if parent else None,
                              iteration=it, model_id=comp.model, prompt=prompt, input_tokens=comp.input_tokens, output_tokens=comp.output_tokens,
                              estimated_cost_usd=comp.estimated_usd, measured_cost_usd=None, evidence_kind=comp.evidence_kind,
                              authorship="llm-generated kernel inside human-written adapter", human_intervention="none (no human edits to this candidate)",
                              notes=f"kind={kind}; stop_reason={comp.stop_reason}")
        adir = self.run_dir / "artifacts" / cid
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "prompt.txt").write_text(prompt)
        (adir / "response.txt").write_text(comp.text)
        # 1 parse
        try:
            src = extract_code(comp.text)
        except ParseError as e:
            rec.update(status="parse_error", failure_reason=str(e), acceptance="rejected", diagnoses=diagnosis.diagnose_parse_error(task, str(e)),
                       simulator_time_s=0.0, profile=self.profile)
            mon.record(score=None)
            return self.memory.add(rec)
        rec.update(source=src, source_hash=source_hash(src), canonical_hash=canonical_hash(src), profile=self.profile)
        # 2 de-duplicate (equivalent up to formatting/renaming)
        twin = self.memory.find_equivalent(task, rec["canonical_hash"])
        if twin:
            rec.update(status="duplicate", acceptance="rejected_duplicate", failure_reason=f"equivalent to {twin['candidate_id']}",
                       diagnoses=[dict(code="DUPLICATE_CANDIDATE", task=task, category="Repeated equivalent candidate", observable_evidence=[f"canonical hash equals {twin['candidate_id']}"],
                                       automatic_repair_appropriate=True, automatic_repair_rationale="ask for a materially different approach", confidence="high", uncertainty="deterministic", seed=None,
                                       likely_causes=["model repeated itself"], suggested_repair_strategies=["change the algorithmic idea, not the formatting"], recommended_additional_experiments=[], stage="dedupe", source="factory_rule")])
            rec["simulator_time_s"] = 0.0
            self.event("duplicate", task=task, candidate=cid, equals=twin["candidate_id"])
            mon.record(duplicate=True)
            return self.memory.add(rec)
        # 3 static validation + sandbox oracle (untrusted code runs only inside the sandbox)
        t_chk = time.time()
        chk = check_kernel(task, src, profile=self.profile)
        rec["sandbox_time_s"] = round(time.time() - t_chk, 3)
        (adir / "check.json").write_text(json.dumps(chk, indent=2))
        if not chk["ok"]:
            rec.update(status="rejected_validation" if chk.get("stage") == "validate" else "rejected_oracle", acceptance="rejected",
                       failure_reason=f"{chk.get('code')}: {chk.get('message')}", diagnoses=diagnosis.diagnose_check(task, chk),
                       simulator_time_s=0.0)   # never reached the simulator: 0 s, not unknown
            self.event("rejected", task=task, candidate=cid, code=chk.get("code"))
            mon.record(score=None)
            return self.memory.add(rec)
        clean = chk["clean"]
        (adir / "kernel.py").write_text(clean)
        # 3b behavioural de-duplication: textually different but identical outputs on every oracle probe
        rec["behaviour_hash"] = (chk.get("oracle") or {}).get("behaviour_hash")
        btwin = self.memory.find_behaviour_twin(task, rec["behaviour_hash"])
        if btwin and self.optimize:   # optimisation runs may legitimately re-time an equivalent kernel: flag, do not skip
            rec["notes"] = (rec.get("notes") or "") + f"; behaviourally equivalent to {btwin['candidate_id']} on the oracle probes"
            btwin = None
        if btwin:
            rec.update(status="duplicate", acceptance="rejected_duplicate", simulator_time_s=0.0,
                       failure_reason=f"behaviourally equivalent to {btwin['candidate_id']} (identical outputs on all {chk['oracle'].get('cases')} oracle probes)",
                       diagnoses=[dict(code="DUPLICATE_CANDIDATE", task=task, category="Behaviourally equivalent candidate",
                                       observable_evidence=[f"behaviour hash equals {btwin['candidate_id']}"], automatic_repair_appropriate=True,
                                       automatic_repair_rationale="ask for a materially different numerical behaviour", confidence="high",
                                       uncertainty="probe set is finite: outputs may differ outside it", seed=None, likely_causes=["model re-expressed an earlier function"],
                                       suggested_repair_strategies=["change the algorithmic idea"], recommended_additional_experiments=[], stage="dedupe", source="factory_rule")])
            self.event("duplicate", task=task, candidate=cid, equals=btwin["candidate_id"], dup_kind="behaviour")
            mon.record(duplicate=True)
            return self.memory.add(rec)
        return self._evaluate_candidate(task, clean, None, parent, it, comp, prompt, kind, mon, incumbent, rec=rec)

    def _evaluate_candidate(self, task, clean, skill_src, parent, iteration, comp, prompt, kind, mon, incumbent, rec=None):
        spec = SPECS[task]
        if rec is None:   # baseline/incumbent evaluation (no model call)
            cid = self.memory.next_id(task)
            src = skill_src
            rec = blank_candidate(task=task, algorithm_version=self.version, candidate_id=cid, parent_id=None, iteration=iteration,
                                  source=clean, source_hash=source_hash(src), canonical_hash=canonical_hash(clean) if clean else None,
                                  evidence_kind=getattr(self.backend, "evidence_kind", "live"), authorship="supplied incumbent skill (not generated in this run)",
                                  human_intervention="unknown", notes="incumbent evaluated to ground the first diagnosis")
            skill = src
            adir = self.run_dir / "artifacts" / cid
            adir.mkdir(parents=True, exist_ok=True)
        else:
            cid = rec["candidate_id"]
            adir = self.run_dir / "artifacts" / cid
            skill = skill_src if skill_src is not None else compose(task, clean, self.adapters.get(task))
        (adir / "skill.py").write_text(skill)
        stage = self._stage(task, skill, cid)
        t_eval = time.time()
        try:
            res = self.evaluate_folder(stage, [task], self.dev_seeds)
        except BackendError as e:
            rec.update(status="simulator_unavailable", acceptance="not_evaluated", failure_reason=f"SIM_INIT_FAILURE: {e}", diagnoses=diagnosis.diagnose_backend_error(task, str(e)),
                       evaluation_wall_s=round(time.time() - t_eval, 2), simulator_time_s=None, profile=self.profile)
            self.memory.add(rec)
            return rec
        body = res["tasks"][task]
        rec["evaluation_wall_s"] = res.get("wall_s") if res.get("wall_s") is not None else round(time.time() - t_eval, 2)
        rec["profile"] = self.profile
        (adir / "result.json").write_text(json.dumps(res, indent=2, default=float))
        s = summarize_runs(body["runs"])
        acq = (res.get("acquisitions") or {}).get(task)
        diag = diagnosis.diagnose_task_result(task, body, acq)
        flat = [d for ds in diag["per_seed"].values() for d in ds]
        incumbent_sum = None
        if incumbent and incumbent.get("official_score") is not None:
            incumbent_sum = dict(clean_rate=incumbent["clean_success_rate"], score=incumbent["official_score"])
        promoted, why = promote(incumbent_sum, s, self.budget)
        rec.update(status="evaluated", success_rate=s["success_rate"], clean_success_rate=s["clean_rate"], official_score=s["score"],
                   simulator_time_s=sum(float(r["seconds"]) for r in body["runs"]), camera_acquisitions=sum(acq) if acq else None,
                   diagnoses=flat, acceptance="promoted" if promoted else "not_promoted",
                   failure_reason=None if s["clean_rate"] == 1.0 else "; ".join(sorted({d["code"] for d in flat if d["code"] != "NARROW_MARGIN"})) or "unspecified",
                   notes=(rec.get("notes") or "") + f"; promotion: {why}")
        (adir / "diagnosis.json").write_text(diagnosis.to_json(diag))
        self.memory.add(rec)
        self.event("evaluated", task=task, candidate=cid, score=s["score"], clean_rate=s["clean_rate"], promoted=promoted, why=why)
        if mon is not None:
            target_met = promoted and not self.optimize and (self.budget.target_score is None or s["score"] >= self.budget.target_score)
            mon.record(score=s["score"], promoted=promoted, target_met=target_met)
        return rec

    # ------------------------------------------------------------------ model-assisted proposal and hypothesis ranking
    def _propose(self, task: str, it: int):
        """One 'propose' call (prompts/propose.txt): a short scientific plan fed into the generation prompt.
        Returns the text, '' when no provider reply was available (replay without record), or None on budget stop."""
        spec = SPECS[task]
        prompt = prompts.render("propose.txt", task_title=spec.title, success_text=spec.success_text, kernel_doc=spec.kernel_doc,
                                observations=knowledge.observations(task, self.profile))
        try:
            comp = self.provider.complete(prompt, max_tokens=600, purpose="propose", key=f"{task}/propose{it}")
        except BudgetExceeded as e:
            self.event("budget_exceeded", task=task, message=str(e))
            return None
        except KeyError:
            return ""
        self._last_proposal = dict(prompt=prompt, text=comp.text, model=comp.model, input_tokens=comp.input_tokens,
                                   output_tokens=comp.output_tokens, estimated_cost_usd=comp.estimated_usd, evidence_kind=comp.evidence_kind)
        self.event("proposal", task=task, iteration=it, tokens=[comp.input_tokens, comp.output_tokens])
        return comp.text.strip()[:2500]

    def _rank_hypotheses(self, task: str, parent: dict, diag: list[dict], it: int) -> list[dict]:
        """One 'diagnose' call (prompts/diagnose.txt) on the ACTUAL failed record. The model may only re-rank codes that
        the deterministic diagnosis already produced; unknown codes are dropped. Pass/fail is never delegated."""
        spec = SPECS[task]
        codes = [d["code"] for d in diag]
        prompt = prompts.render("diagnose.txt", task_title=spec.title, diagnosis_json=json.dumps(diag[:6], indent=1, default=str)[:5000],
                                source=parent.get("source") or "")
        try:
            comp = self.provider.complete(prompt, max_tokens=700, purpose="diagnose", key=f"{task}/diagnose{it}")
        except (BudgetExceeded, KeyError) as e:
            self.event("diagnose_skipped", task=task, reason=type(e).__name__)
            return diag
        from .parsing import extract_json, ParseError
        try:
            ranked = [h for h in (extract_json(comp.text) or {}).get("ranked_hypotheses", []) if h.get("code") in codes]
        except (ParseError, AttributeError, ValueError):
            ranked = []
        parent["llm_hypotheses"] = dict(ranked=ranked, model=comp.model, input_tokens=comp.input_tokens, output_tokens=comp.output_tokens,
                                        estimated_cost_usd=comp.estimated_usd, evidence_kind=comp.evidence_kind)
        self.memory.save()
        order = {h["code"]: i for i, h in enumerate(ranked)}
        out = sorted(diag, key=lambda d: order.get(d["code"], len(order)))
        for d in out:
            h = next((h for h in ranked if h["code"] == d["code"]), None)
            if h:
                d = d.setdefault("model_ranking", dict(reason=str(h.get("reason", ""))[:300], test=str(h.get("test", ""))[:300]))
        return out

    # ------------------------------------------------------------------ bounded parameter repair
    def parameter_repair(self, task: str, rounds: int = 2) -> dict:
        """Ask the model for bounded numeric settings of the trusted adapter (<= ``rounds`` requests) and evaluate each deterministically."""
        from .knobs import modify
        spec = SPECS[task]
        outcome = []
        parent = next((c for c in reversed(self.memory.for_task(task)) if c["status"] == "evaluated"), None)
        if not spec.knobs or parent is None:
            return dict(task=task, rounds=0, note="no bounded parameters or no evaluated candidate to repair")
        incumbent = self.memory.best(task)
        mon = StopMonitor(self.budget)
        for i in range(1, rounds + 1):
            reason = mon.check(self.spent())
            if reason in ("max_cost", "max_wall_time"):
                outcome.append(dict(stopped=reason)); break
            base_src = (self.run_dir / "artifacts" / parent["candidate_id"] / "skill.py").read_text()
            runs = json.loads((self.run_dir / "artifacts" / parent["candidate_id"] / "result.json").read_text())["tasks"][task]["runs"]
            rows = [{k: v for k, v in r.items() if k not in ("seed", "error") and type(v) in (int, float, bool)} for r in runs]
            prompt = prompts.render("parameter_repair.txt", task=task, context=spec.kernel_doc, rows=rows,
                                    knobs=[list(k) for k in spec.knobs], history=prompts.history_text(self.memory.for_task(task)))
            try:
                comp = self.provider.complete(prompt, max_tokens=800, purpose="parameter_repair", key=f"{task}/p{i}")
            except (BudgetExceeded, KeyError) as e:
                outcome.append(dict(stopped=type(e).__name__)); break
            cid = self.memory.next_id(task)
            rec = blank_candidate(task=task, algorithm_version=self.version, candidate_id=cid, parent_id=parent["candidate_id"], iteration=parent["iteration"] + 1 if parent["iteration"] else i,
                                  model_id=comp.model, prompt=prompt, input_tokens=comp.input_tokens, output_tokens=comp.output_tokens, estimated_cost_usd=comp.estimated_usd,
                                  evidence_kind=comp.evidence_kind, authorship="model-chosen bounded parameters inside human-written adapter",
                                  human_intervention="none (ranges and context are code-defined)", notes="kind=parameter_repair")
            adir = self.run_dir / "artifacts" / cid
            adir.mkdir(parents=True, exist_ok=True)
            (adir / "response.txt").write_text(comp.text)
            try:
                from .parsing import extract_json
                new_src = modify(base_src, task, extract_json(comp.text))
            except (ValueError, ParseError) as e:
                rec.update(status="rejected_validation", acceptance="rejected", failure_reason=f"INVALID_PARAMETER_PROPOSAL: {e}", source=None,
                           diagnoses=[dict(task=task, code="INVALID_PARAMETER_PROPOSAL", category=diagnosis.CATALOG["INVALID_PARAMETER_PROPOSAL"], stage="validate", observable_evidence=[str(e)],
                                           automatic_repair_appropriate=True, confidence="high", uncertainty="deterministic", likely_causes=["model ignored bounds or format"],
                                           suggested_repair_strategies=["restate bounds"], recommended_additional_experiments=[], automatic_repair_rationale="cheap retry", seed=None, source="factory_rule")])
                self.memory.add(rec); outcome.append(dict(candidate=cid, status=rec["status"])); mon.record(score=None); continue
            if self.memory.find_equivalent(task, canonical_hash(new_src)):
                rec.update(status="duplicate", acceptance="rejected_duplicate", failure_reason="same settings as an earlier candidate", canonical_hash=canonical_hash(new_src), source_hash=source_hash(new_src))
                self.memory.add(rec); outcome.append(dict(candidate=cid, status="duplicate")); continue
            rec.update(source=new_src, source_hash=source_hash(new_src), canonical_hash=canonical_hash(new_src))
            done = self._evaluate_candidate(task, "", new_src, parent, i, comp, prompt, "parameter_repair", mon, incumbent, rec=rec)
            outcome.append(dict(candidate=cid, status=done["status"], acceptance=done["acceptance"], score=done["official_score"]))
            if done["status"] == "evaluated":
                parent = done
                if done["acceptance"] == "promoted":
                    incumbent = done
        self._finish(task, self.state["tasks"].setdefault(task, {"monitor": {}, "parent_id": None, "stop_reason": None, "pending_diag": []}), "parameter_repair_done")
        return dict(task=task, rounds=len(outcome), outcome=outcome)

    # ------------------------------------------------------------------ finishing, regression, selection
    def _finish(self, task, ts, reason, mon=None):
        ts["stop_reason"] = reason
        if mon is not None:
            ts["monitor"] = mon.state()
        best = self.memory.best(task)
        sel = dict(source="baseline", candidate_id=None, reason="no promoted candidate")
        if best and self.backend and self.reg_seeds and best.get("authorship", "").startswith("llm"):
            sel = self._regression_select(task, best)
        elif best and not self.reg_seeds:
            sel = dict(source="candidate", candidate_id=best["candidate_id"], reason="promoted; regression seeds not configured")
        self.state["selected"][task] = sel
        self._save_state()
        self.event("task_finished", task=task, stop_reason=reason, selected=sel)
        return dict(task=task, stop_reason=reason, selected=sel, candidates=len(self.memory.for_task(task)))

    def _regression_select(self, task, best):
        base_stage = self._stage(task, None, f"reg-base-{task}")
        cand_stage = self._stage(task, (self.run_dir / "artifacts" / best["candidate_id"] / "skill.py").read_text(), f"reg-{best['candidate_id']}")
        try:
            rb = self.evaluate_folder(base_stage, [task], self.reg_seeds)["tasks"][task]
            rc = self.evaluate_folder(cand_stage, [task], self.reg_seeds)["tasks"][task]
        except BackendError as e:
            return dict(source="baseline", candidate_id=None, reason=f"regression not run: {e}")
        sb, sc = summarize_runs(rb["runs"]), summarize_runs(rc["runs"])
        ok, why = regression_ok(sb, sc)
        return dict(source="candidate" if ok else "baseline", candidate_id=best["candidate_id"] if ok else None, reason=why,
                    regression=dict(seeds=list(self.reg_seeds), baseline=sb, candidate=sc))

    def run_all(self, tasks=None, mode="generate"):
        out = []
        for t in tasks or list(SPECS):
            self.log(f"[factory] {t} ({mode})")
            out.append(self.run_task(t, mode))
        dump_json(dict(selected=self.state["selected"], lineage=self.memory.lineage()), self.run_dir / "summary.json")
        return out
