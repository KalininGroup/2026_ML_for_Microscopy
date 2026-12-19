"""Step-by-step review of the factory, in the chronological order of execution.

Each step lists the blocks (graph nodes) and interactions (graph edges) it brings in, the files to read and what to
check. The dashboard draws only what has been validated, plus the step under review (dashed). A step is validated by
the user only (dashboard button, or `python -m skillfactory validation ok N`), and only in order.

State: validation.json at the root of v1 (versioned): {"<id>": {"status": "validated", "at": "...", "note": "..."}}.
Steps with skip=True (image metrics) are passed over until the metrics are reviewed."""
from __future__ import annotations

import json
import time

from . import config

STATE = config.ROOT / "validation.json"

STEPS = [
    dict(id=1, title="Starting a run",
         blocks=["orchestrator"], edges=[],
         files=["skillfactory/__main__.py", "skillfactory/config.py", "skillfactory/bus.py",
                "skillfactory/orchestrator.py (run_all)"],
         check='The command builds the config (model, effort, seeds, budget), picks the LLM, opens a run on the bus (run_start) and starts a task (task_start). Every event becomes one line of events.jsonl and the dashboard follows that run.'),
    dict(id=2, title="Task specification",
         blocks=["prompt", "tasks"], edges=[["orchestrator", "prompt"], ["tasks", "prompt"]],
         files=["skillfactory/tasks.py", "skillfactory/prompts.py (build)"],
         check='The orchestrator asks for a prompt; the Tasks block supplies start, goal, success criterion, parameters, expected return and reference methods (empty in v1), as in the 3.13 README.'),
    dict(id=3, title="Lessons from memory",
         blocks=["memory"], edges=[["memory", "prompt"]],
         files=["skillfactory/memory.py (relevant)", "docs/lessons.md"],
         check='Memory supplies the Global lessons plus those of the task; seed_only keeps only the [seed] lessons written by the team (decision 0005).'),
    dict(id=4, title="Building the prompt (1st iteration)",
         blocks=["llm"], edges=[["prompt", "llm"]],
         files=["skillfactory/prompts.py (SYSTEM, build)"],
         check="Stable system prompt (rules, skill format, answer format), cached; variable message = task + lessons + empty history + 'write the first version'. No image at the 1st iteration."),
    dict(id=5, title="Calling the LLM",
         blocks=[], edges=[["llm", "orchestrator"]],
         files=["skillfactory/llm.py"],
         check='One call per iteration: Opus 5.5, adaptive thinking, effort, cached system prompt, server-side fallback; tokens and duration logged; refusals and max_tokens cut-offs raised. Tested with FakeLLM; a real call needs credentials (and costs money).'),
    dict(id=6, title="Parsing the answer and static check",
         blocks=["static_check"], edges=[["orchestrator", "static_check"], ["static_check", "orchestrator"]],
         files=["skillfactory/orchestrator.py (parse)", "skillfactory/static_check.py"],
         check="The answer is split (analysis, code, lesson) and written (answer.md, skill.py). The challenge rules are checked with no twin: allowed imports, no get_value / configuration / 'twin.', SKILL and run() present, right task. Faulty code goes back to the orchestrator (rejected)."),
    dict(id=7, title="Bundler",
         blocks=["bundler"], edges=[["static_check", "bundler"], ["bundler", "evaluator"]],
         files=["skillfactory/bundler.py"],
         check="Accepted code is made self-contained: `from skillkit import ...` is replaced by the kit's source, once. The delivered file still obeys the rules."),
    dict(id=8, title="Evaluator: child process, time limit, crash",
         blocks=["evaluator"], edges=[],
         files=["skillfactory/evaluator.py (evaluate)", "skillfactory/bus.py (child_env)"],
         check="The skill runs in a child process that joins the same run on the bus. A crash or a time-out gives a 'fatal' report without taking the factory down."),
    dict(id=9, title="Twin: preparing a seed",
         blocks=["twin"], edges=[["evaluator", "twin"]],
         files=["skillfactory/evaluator.py (evaluate_real)", "MLM3_Challenges/mlm3/skills.py (prepare)"],
         check="For each seed, the official bench puts the twin in a random start state (seeded) and returns the skill's parameters. The ground truth before the skill is read (factory only)."),
    dict(id=10, title="Guard: running the skill",
         blocks=["guard"], edges=[["evaluator", "guard"], ["guard", "twin"], ["guard", "evaluator"]],
         files=["skillfactory/guard.py"],
         check='The skill only sees a proxy: every AutoScript call and setting is traced (to the twin), and access to the twin console (configuration / get_value) is blocked.'),
    dict(id=11, title="Image metrics", skip=True,
         blocks=["metrics"], edges=[["guard", "metrics"], ["metrics", "feedback"], ["metrics", "prompt"]],
         files=["skillfactory/metrics.py", "skillfactory/skillkit.py"],
         check='Skipped: the metrics will be reviewed later.'),
    dict(id=12, title="Bench verdict",
         blocks=[], edges=[["twin", "evaluator"]],
         files=["skillfactory/evaluator.py (evaluate_real)", "MLM3_Challenges/mlm3/skills.py (check)"],
         check='The official bench judges the result with the ground truth; the evaluator keeps success, duration, exception, output, truth before/after, trace and thumbnails, and computes success rate and score.'),
    dict(id=13, title="Report and feedback",
         blocks=["feedback"], edges=[["evaluator", "feedback"], ["feedback", "orchestrator"]],
         files=["skillfactory/feedback.py"],
         check='The report becomes (1) a summary for the orchestrator and (2) the text Claude reads: numbers per seed, truth before/after, exception, AutoScript trace, warnings, and 2 thumbnails.'),
    dict(id=14, title="Smoke -> train ladder",
         blocks=[], edges=[],
         files=["skillfactory/orchestrator.py (assess)", "skillfactory/config.py (Seeds)"],
         check='A skill first plays 2 seeds (smoke); only if it passes them all are the 3 other train seeds played and merged. Saves twin time on failed drafts.'),
    dict(id=15, title="Selector and lesson",
         blocks=["selector"], edges=[["orchestrator", "selector"], ["orchestrator", "memory"]],
         files=["skillfactory/selector.py (offer)", "skillfactory/memory.py (add)"],
         check="The best candidate is kept (success, then a safe margin, then speed): a bad repair never loses a good skill. Claude's lesson is added to the right section, tagged (task, iteration, score)."),
    dict(id=16, title="Decision: repair, harden, tune or freeze",
         blocks=["optimizer"], edges=[["selector", "orchestrator"], ["selector", "optimizer"],
                                      ["optimizer", "orchestrator"]],
         files=["skillfactory/selector.py (decide)", "skillfactory/optimizer.py (stub)"],
         check='Train 100 % with the worst seed at most 70 % of the tolerance -> freeze; train 100 % closer to the limit -> harden (at most 2 extra LLM calls, then freeze); best >= 60 % -> tune (optimizer, stub in v1) then repair; otherwise repair.'),
    dict(id=17, title="2nd iteration: repair prompt",
         blocks=[], edges=[],
         files=["skillfactory/prompts.py (build)", "skillfactory/orchestrator.py (history)"],
         check='The repair prompt holds the history, the best candidate if it differs, the last attempt, its detailed result and the thumbnails.'),
    dict(id=18, title="Freeze, delivery, holdout",
         blocks=["freezer", "skills"], edges=[["selector", "freezer"], ["freezer", "evaluator"],
                                             ["freezer", "skills"], ["freezer", "orchestrator"]],
         files=["skillfactory/freezer.py"],
         check='The best candidate plays the val seeds (gate at 80 %); if it passes, it is delivered to skills/ (self-contained file), then evaluated on the holdout seeds for the report only.'),
    dict(id=19, title="Journal and end of run",
         blocks=["journal"], edges=[],
         files=["skillfactory/journal.py", "skillfactory/orchestrator.py (run_all)"],
         check="Cost per task (LLM calls, tokens, $, twin seconds, evaluations, frozen, holdout) is recomputed from the run's events; run_end closes the run."),
    dict(id=20, title="Full loop (fake LLM, real twin)",
         blocks=[], edges=[],
         files=["all"],
         check='The whole loop on the real twin with FakeLLM: the placeholder skills fail, the loop repairs until the budget runs out, then gives up cleanly.'),
    dict(id=21, title="Seed survey (step 1)",
         blocks=["probe"], edges=[["orchestrator", "probe"], ["probe", "evaluator"], ["probe", "prompt"]],
         files=["skillfactory/probe.py", "skillfactory/skillkit.py (survey)", "skillfactory/prompts.py (SYSTEM, build)",
                "skillfactory/feedback.py (text)"],
         check="Before the first draft, a probe skill that only calls survey() runs on every train seed; Claude gets the "
               "table (beam, lit fraction, contrast, particles, readings) next to the ground truth. Every skill must "
               "call survey() first, branch on it, and return state + decisions; the feedback shows them per seed."),
]

BY_ID = {s["id"]: s for s in STEPS}


def load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(state: dict):
    STATE.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n")


def current(state: dict | None = None):
    """The first step that is neither validated nor skipped."""
    state = load() if state is None else state
    for s in STEPS:
        if not s.get("skip") and state.get(str(s["id"]), {}).get("status") != "validated":
            return s
    return None


def validate(step_id: int, note: str = "") -> str:
    state = load()
    cur = current(state)
    if cur is None:
        return "all steps are already validated"
    if cur["id"] != step_id:
        return "refused: the step under review is %d (%s), not %d" % (cur["id"], cur["title"], step_id)
    state[str(step_id)] = {"status": "validated", "at": time.strftime("%Y-%m-%d %H:%M"), "note": note}
    save(state)
    return "step %d validated" % step_id


def reopen(step_id: int) -> str:
    """Un-validates a step and every later one (order matters)."""
    state = load()
    for s in STEPS:
        if s["id"] >= step_id:
            state.pop(str(s["id"]), None)
    save(state)
    return "steps %d and later reopened" % step_id


def view() -> dict:
    state = load()
    cur = current(state)
    return {"steps": STEPS, "state": state, "current": cur["id"] if cur else None}
