"""Block `orchestrator`: the loop for one task.

  probe (step 1: survey the train seeds, once) ->
  prompt -> llm -> static_check -> bundler -> evaluator (smoke -> train) -> feedback -> selector
     ^                                                                                   |
     +------------------------------ repair / tune (optimizer) <-------------------------+
                                                                         freeze -> val -> skills/ -> holdout
Every hop is an event on the bus; the dashboard draws them live."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import bus, config, diagnose, feedback, memory, optimizer, probe, prompts, static_check
from .bundler import bundle
from .evaluator import evaluate
from .freezer import freeze
from .selector import Selector
from .tasks import TASKS


def parse(answer: str):
    code = re.search(r"<code>\s*```(?:python)?\s*\n(.*?)```\s*</code>", answer, re.S) \
        or re.search(r"```python\s*\n(.*?)```", answer, re.S)
    lesson = re.search(r'<lesson(?:\s+scope="(\w+)")?>(.*?)</lesson>', answer, re.S)
    analysis = re.search(r"<analysis>(.*?)</analysis>", answer, re.S)
    return (code.group(1) if code else None,
            (lesson.group(2).strip(), lesson.group(1) or "task") if lesson else ("", "task"),
            analysis.group(1).strip() if analysis else "")


def parse_memory(answer: str) -> dict:
    """Memory parts of an answer: up to 3 (lesson, scope), the diagnosis, the lesson ids Claude says it applied."""
    lessons = [(t.strip(), sc or "task") for sc, t in re.findall(r'<lesson(?:\s+scope="(\w+)")?>(.*?)</lesson>',
                                                                   answer, re.S) if t.strip()][:3]
    diag = re.search(r"<diagnosis>(.*?)</diagnosis>", answer, re.S)
    used = re.search(r"<used>(.*?)</used>", answer, re.S)
    return {"lessons": lessons, "diagnosis": " ".join(diag.group(1).split()) if diag else "",
            "used": sorted(set(re.findall(r"\bL\d+\b", used.group(1)))) if used else []}


class Orchestrator:
    def __init__(self, task: str, cfg: config.Config, llm, seed_lessons_only: bool = False, start_code: str | None = None):
        import copy
        self.task, self.cfg, self.llm, self.seed_only = task, copy.deepcopy(cfg), llm, seed_lessons_only
        self.start_code = start_code                     # a draft to evaluate as iteration 1 (no LLM call)
        self.dir = config.RUNS / bus.RUN_ID / task
        self.selector = Selector(self.cfg, task)
        self.history: list[dict] = []
        self.survey: list[dict] = []
        self.prev_ok = None                              # per-seed results of the previous evaluated iteration (votes)

    def _stage(self, it, stage, text=""):
        bus.status("orchestrator", "busy", "%s it%d: %s %s" % (self.task, it, stage, text), stage=stage)

    def _survey_and_select(self) -> list[dict]:
        s = self.cfg.seeds
        if not s.select:
            return probe.survey_seeds(self.task, s.train, self.dir, self.cfg)
        pool = probe.survey_seeds(self.task, s.train_pool, self.dir, self.cfg)
        vpool = probe.survey_seeds(self.task, s.val_pool, self.dir, self.cfg, name="probe_val")
        train, lab_t, cnt_t = probe.select(pool, self.task, s.n_train)
        val, lab_v, cnt_v = probe.select(vpool, self.task, s.n_val)
        s.train, s.val, s.smoke = tuple(train), tuple(val), probe.smoke_pair(train, lab_t, cnt_t)
        s.labels = {**lab_t, **lab_v}
        bus.emit("probe", "orchestrator", "seed_selection", smoke=list(s.smoke), train=list(s.train), val=list(s.val),
                 train_pool_conditions=cnt_t, val_pool_conditions=cnt_v,
                 train_conditions={str(x): lab_t[x] for x in train}, val_conditions={str(x): lab_v[x] for x in val})
        bus.status("probe", "ok", "selected train %s, val %s" % (list(s.train), list(s.val)))
        return [r for r in pool if r["seed"] in train]

    def assess(self, path: Path, it: int):
        s = self.cfg.seeds
        self._stage(it, "smoke")
        ev = evaluate(path, self.task, s.smoke, self.dir / ("it%02d" % it) / "smoke", self.cfg, "smoke")
        if ev["success_rate"] < 1.0:
            return ev, "smoke"
        rest = [x for x in s.train if x not in s.smoke]
        if not rest:
            return ev, "train"
        self._stage(it, "train")
        ev2 = evaluate(path, self.task, rest, self.dir / ("it%02d" % it) / "train", self.cfg, "train")
        runs = ev["runs"] + ev2["runs"]
        n = len(runs) or 1
        rate, mean_t = sum(r["ok"] for r in runs) / n, sum(r["seconds"] for r in runs) / n
        return {"task": self.task, "seeds": [r["seed"] for r in runs], "success_rate": rate, "mean_seconds": mean_t,
                "score": rate / (1 + mean_t / 300), "twin_seconds": ev["twin_seconds"] + ev2["twin_seconds"],
                "runs": runs}, "train"

    def run(self) -> dict:
        b = self.cfg.budget
        last_code, last_ev, note = None, None, None
        with bus.context(task=self.task):
            bus.emit("orchestrator", None, "task_start", budget=b.max_iterations)
            with bus.context(it=0):                          # step 1: survey the train seeds before any draft
                self._stage(0, "survey")
                try:
                    self.survey = self._survey_and_select()
                except Exception as ex:                      # a missing survey must not stop the loop
                    bus.status("probe", "fail", repr(ex)[:80])
                    self.survey = []
            for it in range(1, b.max_iterations + 1):
                with bus.context(it=it):
                    self._stage(it, "draft" if it == 1 else ("harden" if note else "repair"))
                    bus.emit("orchestrator", "prompt", "build")
                    content = prompts.build(self.task, self.history, last_code, last_ev, self.selector.best,
                                            self.cfg, self.seed_only, self.survey, note)
                    note = None
                    if it == 1 and self.start_code:
                        bus.emit("orchestrator", None, "start_from", lines=self.start_code.count("\n") + 1)
                        answer = ("<analysis>Starting point: the team's published draft, evaluated as is.</analysis>\n"
                                  "<code>```python\n%s```</code>" % self.start_code)
                    else:
                        answer = self.llm.ask(prompts.SYSTEM, content)
                    d = self.dir / ("it%02d" % it)
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "answer.md").write_text(answer)
                    code, _, analysis = parse(answer)
                    mem = parse_memory(answer)
                    shown = set(memory.last_ids(self.task))
                    used = [x for x in mem["used"] if x in shown][:memory.MAX_USED]   # ids really in the prompt
                    if code is None:
                        last_ev = "Your answer had no <code> block."
                        self.history.append({"it": it, "summary": "no code"})
                        continue
                    (d / "skill.py").write_text(code)
                    last_code = code
                    self._stage(it, "static")
                    bus.emit("orchestrator", "static_check", "code", lines=code.count("\n") + 1)
                    full = bundle(code, emit=False)
                    errs = static_check.check(full, self.task)
                    if errs:
                        last_ev = "Rejected by the static check (no twin time spent):\n- " + "\n- ".join(errs)
                        self.history.append({"it": it, "summary": "static check failed: " + "; ".join(errs)[:200]})
                        continue
                    path = d / "skill_bundled.py"
                    path.write_text(bundle(code))
                    last_ev, stage = self.assess(path, it)
                    try:                                     # automatic cause search, kept for the human analyst
                        (d / "diagnosis.json").write_text(json.dumps(diagnose.correlate(last_ev, self.task), indent=1))
                    except Exception:
                        pass
                    fb = feedback.digest(last_ev, self.task)
                    bus.emit("orchestrator", "selector", "candidate", stage=stage, success_rate=fb["success_rate"])
                    self.selector.offer(it, path, code, last_ev, stage)
                    rate = last_ev["success_rate"]
                    now = {r["seed"]: bool(r["ok"]) for r in last_ev.get("runs", [])}
                    common = sorted(set(now) & set(self.prev_ok or {}))
                    if used and len(common) >= memory.MIN_PAIRED:   # paired: same seeds, same start
                        d = sum(now[x] for x in common) - sum(self.prev_ok[x] for x in common)
                        if d:
                            bus.emit("orchestrator", "memory", "vote", used=used, delta=1 if d > 0 else -1,
                                     paired_seeds=common)
                            memory.vote(used, 1 if d > 0 else -1)
                    self.prev_ok = now
                    for lesson, scope in mem["lessons"]:
                        bus.emit("orchestrator", "memory", "lesson", scope=scope)
                        memory.add(self.task, lesson, scope, "%s it%d %s %.0f%%"
                                   % (self.task, it, stage, 100 * rate))
                    w = fb.get("worst_error_frac")
                    self.history.append({"it": it, "summary": "%s: success %.0f%%, %.1f s%s. %s" % (
                        stage, 100 * last_ev["success_rate"], last_ev["mean_seconds"],
                        "" if w is None else ", worst seed at %.0f%% of the tolerance" % (100 * w),
                        ("cause: %s. " % mem["diagnosis"][:140] if mem["diagnosis"] else "") + analysis[:160])})
                    nxt = self.selector.decide()
                    if nxt == "freeze":
                        break
                    if nxt == "harden":
                        note = self.selector.harden_note()
                    if nxt == "tune":
                        optimizer.tune(path, code, last_ev, self.cfg)
            best = self.selector.best
            if not best or best["ev"]["success_rate"] == 0:
                bus.emit("orchestrator", None, "give_up")
                bus.status("orchestrator", "fail", "%s: gave up" % self.task)
                return {"task": self.task, "frozen": None}
            if best["stage"] != "train" or best["ev"]["success_rate"] < b.val_success:
                # budget spent below the gate: val (~6 seeds) could not pass, do not spend twin time on it
                bus.emit("orchestrator", None, "give_up", reason="best below val gate", best_it=best["it"],
                         best_stage=best["stage"], best_success=best["ev"]["success_rate"])
                bus.status("orchestrator", "fail", "%s: best it%d %s %.0f%% < val gate %.0f%%, not frozen"
                           % (self.task, best["it"], best["stage"], 100 * best["ev"]["success_rate"],
                              100 * b.val_success))
                return {"task": self.task, "frozen": None, "best_it": best["it"]}
            with bus.context(it=best["it"]):
                self._stage(best["it"], "freeze")
                bus.emit("selector", "freezer", "best", it=best["it"])
                out = freeze(self.task, best, self.cfg, self.dir)
            bus.status("orchestrator", "ok" if out.get("frozen") else "fail",
                       "%s: %s" % (self.task, "frozen" if out.get("frozen") else "not frozen"))
            return out


def run_all(tasks, cfg, llm, seed_lessons_only=False, start_from: Path | None = None) -> list[dict]:
    bus.emit("orchestrator", None, "run_start", tasks=list(tasks), fake=cfg.fake, model="fake" if cfg.fake else cfg.model)
    t0 = time.time()
    def draft(t):
        if not start_from:
            return None
        f = start_from / ("%s.py" % t) if start_from.is_dir() else start_from
        return f.read_text() if f.exists() else None
    from .tasks import ORDER
    tasks = sorted(tasks, key=lambda t: ORDER.index(t) if t in ORDER else len(ORDER))   # upstream skills first
    outs = []
    for t in tasks:
        failed = [o["task"] for o in outs if not o.get("frozen") and o["task"] in TASKS[t]["depends"]]
        if failed:                                         # the chain: this task needs what they should have delivered
            bus.status("orchestrator", "busy", "%s: upstream %s not frozen in this run" % (t, ", ".join(failed)))
            bus.emit("orchestrator", None, "upstream_missing", task=t, upstream=failed)
        outs.append(Orchestrator(t, cfg, llm, seed_lessons_only, draft(t)).run())
    bus.emit("orchestrator", None, "run_end", seconds=round(time.time() - t0, 1),
             frozen=[o["task"] for o in outs if o.get("frozen")])
    return outs
