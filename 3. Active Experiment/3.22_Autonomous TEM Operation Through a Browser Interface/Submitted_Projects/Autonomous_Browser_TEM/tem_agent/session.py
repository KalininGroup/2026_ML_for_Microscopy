"""Task session: the planner writes a protocol for each user task, the operator executes it.

A task (from --task, the live console, or the terminal) goes to the planner (`PlanTask`). Using the instrument
manual, the instrument constraints, example protocols, the session history and the current screenshot, it writes a
complete operating protocol of the same kind as protocols/*.yaml (name, objective, task constraints, steps with
visual success criteria). The protocol is saved as runs/<ts>/protocol_taskNN.yaml and executed by the same
operator/verifier loop on the still-running microscope. Each task gets report_taskNN.md / run_taskNN.json.

Constraints: if the planner needs an instrument constraint broken, the supervisor is asked BEFORE anything runs.
Allowed -> the constraint is marked WAIVED for that task only. Denied -> the planner re-plans within the
constraints (once); if it still cannot, the task is not run. The operator can also ask mid-step (ask_user).

Refinement: if a task fails, the planner gets a failure analysis (step outcomes, verifier issues, last actions)
and writes an improved protocol from the current state, up to `rounds` times (--refine-rounds, or per task in the
console). Files of round k: protocol_taskNN_rk.yaml, report_taskNN_rk.md. A task stopped by the supervisor is not
refined.
"""

from __future__ import annotations

import json
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import dspy

from .agent import RunResult, TEMOperatorAgent
from .live import EventBus, StopRequested
from .protocol import Instrument, Protocol, Step
from .report import write_report
from .signatures import PlanTask

END_WORDS = {"quit", "exit", "end", "bye", ":q"}
YES_WORDS = ("y", "yes", "allow", "ok", "approve", "ja")


class TaskPlanner(dspy.Module):
    def __init__(self, examples: str = "(no examples)", auto_survey: bool = True):
        super().__init__()
        self.examples = examples
        self.auto_survey = auto_survey          # full read-only survey before the first plan of the session
        self.survey_notes: list[str] = []      # findings of read-only instrument surveys, kept for the whole session
        self.plan = dspy.ChainOfThought(PlanTask)

    def forward(self, request: str, instrument: Instrument, session_history: str, screenshot,
                waived: list[str] | None = None, previous_attempts: list[str] | None = None) -> dspy.Prediction:
        constraints = [f"- {c}" for c in instrument.constraints]
        constraints += [f"- WAIVED by the supervisor for this task: {w}" for w in waived or []]
        return self.plan(request=request, ui_guide=instrument.ui_guide,
                         constraints="\n".join(constraints) or "(none)", example_protocols=self.examples,
                         session_history=session_history or "(nothing yet)",
                         previous_attempts="\n\n".join(previous_attempts or []) or "(first attempt)",
                         instrument_survey="\n\n".join(self.survey_notes[-4:]) or "(no survey yet)",
                         screenshot=screenshot)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", s.lower()).strip("_")[:24] or "step"


def plan_to_protocol(pred, instrument: Instrument, n: int, request: str, rnd: int = 0, rounds: int = 0) -> Protocol:
    steps, seen = [], set()
    prefix = f"t{n}" + (f"r{rnd}" if rnd else "")
    for i, s in enumerate(pred.steps or [], 1):
        sid = f"{prefix}_{_slug(s.id or s.title)}"
        if sid in seen:  # step ids must be unique (UI and trace key on them)
            sid = f"{sid}_{i}"
        seen.add(sid)
        steps.append(Step(id=sid, title=s.title, instruction=s.instruction, success=s.success,
                          hold_s=max(0.0, min(float(s.hold_s or 0), 30.0)),
                          max_actions=max(4, min(int(s.max_actions or 12), 30)),
                          verify=bool(s.verify), critical=bool(s.critical),
                          record=[r for r in (getattr(s, "record", None) or []) if str(r).strip()]))
    name = (getattr(pred, "name", "") or "").strip() or request[:80]
    label = f"Task {n}" + (f" (refinement {rnd}/{rounds})" if rnd else "")
    proto = Protocol(name=f"{label}: {name}", objective=pred.objective or request, steps=steps,
                     constraints=[c for c in (getattr(pred, "task_constraints", None) or []) if c.strip()],
                     source="planner")
    return proto.with_instrument(instrument)


def summarize(result: RunResult, label: str) -> str:
    lines = [f"{label}: {'PASSED' if result.passed else 'FAILED'}"]
    for r in result.steps:
        lines.append(f"  - [{r.status}] {r.title}"
                     + (f" | readouts: {json.dumps(r.readouts)[:300]}" if r.readouts else "")
                     + (f" | note: {r.note}" if r.note else ""))
    return "\n".join(lines)


def failure_digest(proto: Protocol, result: RunResult, rnd: int, limit: int = 6000) -> str:
    """What went wrong in one attempt, for the planner's refinement round."""
    steps = {s.id: s for s in proto.steps}
    lines = [f"Attempt {rnd + 1}: protocol '{proto.name}' FAILED"]
    for r in result.steps:
        st = steps.get(r.id)
        budget = f"{r.actions_used}/{st.max_actions}" if st else str(r.actions_used)
        lines.append(f"- [{r.status.upper()}] {r.title} (actions {budget}, verifier checks {r.verifier_attempts})")
        if st and r.status != "passed":
            lines.append(f"  instruction was: {st.instruction.strip()[:400]}")
            lines.append(f"  success was: {st.success.strip()[:300]}")
            if st.record:
                lines.append(f"  values to report were: {', '.join(st.record)}")
        if r.status != "passed":
            if r.verifier.get("issue"):
                lines.append(f"  verifier issue: {r.verifier['issue'][:400]}")
            if r.verifier.get("evidence"):
                lines.append(f"  verifier saw: {r.verifier['evidence'][:300]}")
            if r.note:
                lines.append(f"  note: {r.note[:200]}")
            for a in r.log[-6:]:
                act = a.action
                lines.append(f"  action {a.n}: {act.get('kind')} {act.get('target', '')} -> {a.result[:160]}"
                             f" | saw: {a.observation[:160]}")
            for q in r.asks:
                lines.append(f"  asked supervisor: {q.get('question')} -> {'ALLOWED' if q.get('allowed') else 'DENIED'}")
        if r.readouts:
            lines.append(f"  readouts: {json.dumps(r.readouts)[:300]}")
    return "\n".join(lines)[:limit]


def load_failed_run(run_json: str | Path, instrument=None) -> tuple[str, list[str]]:
    """A stored run (runs/<ts>/run_taskNN.json, or run.json of a --protocol run) -> (request, [failure digest]).

    Used by --refine-from: the planner gets the same failure analysis as an in-session refinement round."""
    from .agent import ActionLog, StepRecord
    path = Path(run_json)
    d = json.loads(path.read_text())
    m = re.search(r"task(\d+)", path.stem)
    proto_file = path.with_name(f"protocol_task{m.group(1)}.yaml") if m else None
    if proto_file and proto_file.exists():
        proto = Protocol.load(proto_file)
    else:                          # a --protocol run: protocol only known by name -> rebuild the steps from the json
        proto = Protocol(name=d.get("protocol", "?"))
    if instrument is not None:
        proto = proto.with_instrument(instrument)
    steps = []
    for s in d.get("steps", []):
        log = [ActionLog(**{k: v for k, v in a.items() if k in ActionLog.__dataclass_fields__}) for a in s.get("log", [])]
        kw = {k: v for k, v in s.items() if k in StepRecord.__dataclass_fields__ and k != "log"}
        steps.append(StepRecord(log=log, **kw))
    result = RunResult(protocol=d.get("protocol", proto.name), passed=bool(d.get("passed")), steps=steps,
                       duration_s=d.get("duration_s", 0.0))
    request = ""
    trace = path.with_name("trace.jsonl")
    if m and trace.exists():
        for line in trace.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("kind") == "plan" and e.get("task") == int(m.group(1)) and e.get("request"):
                request = e["request"]
    goal = f"Complete the protocol '{proto.name}'. Objective: {proto.objective.strip()}"
    if request:
        goal += f"\n(The operator's original request was: {request})"
    digest = failure_digest(proto, result, 0) + (
        "\nNOTE: that attempt ran in an EARLIER session. The instrument has since been restarted: it is in its "
        "initial state now, not where that attempt left it. Plan from the current screenshot.")
    return goal, [digest]


def _stopped_by_user(result: RunResult) -> bool:
    return any("stopped by supervisor" in (r.note or "") for r in result.steps)


def start_terminal_reader(bus: EventBus):
    """Lines typed in the terminal become tasks, or answers while the agent waits for one ('y ...' / 'n ...')."""
    if not sys.stdin.isatty():
        return

    def loop():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            if bus.pending_ask is not None:
                word, _, rest = line.partition(" ")
                bus.control("answer", rest if word.lower() in YES_WORDS + ("n", "no", "deny") else line,
                            allowed=word.lower() in YES_WORDS)
            elif line.lower() in END_WORDS:
                bus.control("end")
            elif re.match(r"^rounds?=\d+\s", line):  # "rounds=3 <task>" sets refinement rounds for this task
                head, _, rest = line.partition(" ")
                bus.control("task", rest, rounds=head.split("=")[1])
            else:
                bus.control("task", line)

    threading.Thread(target=loop, daemon=True, name="terminal-tasks").start()


def _next_task(bus: EventBus, exit_when_idle: bool) -> tuple[str, str, dict]:
    while True:  # short timeouts keep Ctrl+C responsive
        try:
            return bus.tasks.get(timeout=0.5)
        except queue.Empty:
            if exit_when_idle:
                return "end", "", {}


def _emit_plan(agent: TEMOperatorAgent, n: int, text: str, pred, proto: Protocol, frame, waivers, yaml_file=None,
               rnd: int = 0, rounds: int = 0):
    agent._emit("plan", task=n, round=rnd, rounds=rounds, request=text, reply=pred.reply, name=proto.name, objective=proto.objective,
                reasoning=getattr(pred, "reasoning", ""), frame=frame, protocol_file=yaml_file,
                task_constraints=[c for c in (getattr(pred, "task_constraints", None) or [])],
                waivers=waivers,
                steps=[{"id": s.id, "title": s.title, "instruction": s.instruction, "success": s.success,
                        "max_actions": s.max_actions, "hold_s": s.hold_s, "critical": s.critical, "record": s.record}
                       for s in proto.steps])


MAX_SURVEYS_PER_PLAN = 2
SURVEY_ACTIONS = 24
FULL_SURVEY_ACTIONS = 45
FULL_SURVEY = (
    "a COMPLETE inventory of the instrument UI before any planning. Open every window the UI guide names (and any "
    "other window, menu or panel you discover), and scroll each panel and list from top to bottom until its end, so "
    "that no knob row, button, mode switch, aperture, detector or readout is missed. Expand and collapse sections to "
    "see both states, and note which window states exclude each other. Report each control with its current value "
    "and its kind (+/- knob, toggle, LED, mode button, readout, alert), and say which window it is in. Finish with "
    "the windows open that show the knob rows and the main readouts.")


def _run_survey(agent: TEMOperatorAgent, instrument: Instrument, n: int, sfx: str, what: str,
                run_dir: Path, k: int, max_actions: int = SURVEY_ACTIONS) -> str:
    """A read-only exploration of the UI requested by the planner; returns its findings as text."""
    step = Step(id=f"t{n}_survey{k}", title="Survey the instrument controls (read-only)",
                instruction=(f"Explore the instrument UI to find out which controls and readouts are available. The "
                             f"planner wants to know: {what.strip()}\nOpen or bring forward the windows you need, "
                             f"expand/collapse panels, scroll through all knob rows and menus, hover and zoom to read "
                             f"labels. In `readouts` report every control, mode, button, LED and readout you find, "
                             f"with its current value (key = its label). Do NOT change any instrument setting. "
                             f"When you have covered what the planner asked for, use step_done."),
                success="(survey step: not verified)", max_actions=max_actions, verify=False)
    proto = Protocol(name=f"Task {n}: survey of the instrument UI", objective="Read-only survey for the planner.",
                     steps=[step]).with_instrument(instrument)
    proto.constraints = list(proto.constraints) + [
        "SURVEY: do not change any instrument setting (no knob +/-, no mode or aperture changes, no stage or beam "
        "changes); only open/close windows, expand/collapse panels, scroll, hover, zoom."]
    agent.protocol = proto
    result = agent()
    rec = result.steps[0] if result.steps else None
    lines = [f"SURVEY {k} (task {n}) asked: {what.strip()}"]
    if rec:
        readouts = {}
        for a in rec.log:
            readouts.update(a.readouts or {})
        readouts.update(rec.readouts or {})
        if readouts:
            lines.append("found controls/readouts: " + json.dumps(readouts, ensure_ascii=False)[:3000])
        seen = [a.observation.strip() for a in rec.log if a.observation]
        for i, o in enumerate(seen[-10:], 1):
            lines.append(f"saw {i}: {o[:300]}")
        lines.append(f"(survey {rec.status}, {rec.actions_used} actions)")
    (run_dir / f"survey_{sfx}_{k}.txt").write_text("\n".join(lines))
    return "\n".join(lines)


def _plan_and_run(agent: TEMOperatorAgent, planner: TaskPlanner, planner_lm, instrument: Instrument,
                  bus: EventBus, run_dir: Path, history: list[str], n: int, text: str,
                  cost_fn: Callable[[], tuple[int, float]], print_fn, rnd: int, rounds: int,
                  attempts: list[str], waived: list[str]) -> tuple[RunResult, Protocol] | None:
    """One round: plan (asking for constraint waivers if needed), then execute. None = nothing was run."""
    sfx = f"task{n:02d}" + (f"_r{rnd}" if rnd else "")
    tag = f"task {n}" + (f" · refinement {rnd}/{rounds}" if rnd else "")
    denied: list[str] = []
    surveys = 0
    attempt = 0
    if planner.auto_survey and not planner.survey_notes:   # observe the whole instrument before the first plan
        agent._emit("plan", task=n, round=rnd, rounds=rounds, request=text, frame=None, reasoning="",
                    name="Full survey before planning", steps=[], survey=FULL_SURVEY,
                    reply="Before the first plan of this session the operator surveys the whole instrument UI "
                          "(read-only), so the planner knows every available control.")
        agent.log(f"\n== Task {n}: full read-only survey of the instrument before planning")
        try:
            planner.survey_notes.append(_run_survey(agent, instrument, n, sfx, FULL_SURVEY, run_dir, 0,
                                                    max_actions=FULL_SURVEY_ACTIONS))
        except StopRequested:
            history.append("SUPERVISOR: stopped the task during the survey")
            return None
        history.append(f"SURVEY: full instrument survey done ({tag})")
    while attempt < 2:  # second attempt only after the supervisor denied a waiver
        agent.current_role, agent.current_step = "planner", None
        agent._emit("thinking", role="planner", step=tag, frame=None)
        obs = agent.env.observe(tag=f"{sfx}_plan")
        frame = agent._rel(obs.path)
        request = text if not denied else (
            f"{text}\n\n(The supervisor did NOT allow breaking: {'; '.join(denied)}. Write a protocol that respects "
            f"these constraints, or return no steps and explain why the task cannot be done without breaking them.)")
        try:
            with dspy.context(lm=planner_lm):
                pred = planner(request=request, instrument=instrument, waived=waived, previous_attempts=attempts,
                               session_history="\n".join(history[-40:]), screenshot=dspy.Image(obs.annotated))
        except Exception as e:
            agent._emit("plan", task=n, round=rnd, rounds=rounds, request=text, reply=f"Planning failed: {e}",
                        steps=[], frame=frame)
            history.append(f"PLANNER: planning failed ({e})")
            return None
        survey_req = (getattr(pred, "survey_request", "") or "").strip()
        if survey_req and surveys < MAX_SURVEYS_PER_PLAN:
            surveys += 1
            agent._emit("plan", task=n, round=rnd, rounds=rounds, request=text, frame=frame,
                        reasoning=getattr(pred, "reasoning", ""), name="Survey before planning",
                        reply=f"Before planning I want to see the instrument's controls: {survey_req}",
                        steps=[], survey=survey_req)
            history.append(f"PLANNER ({tag}): survey first: {survey_req}")
            agent.log(f"\n== Task {n}: planner requests a read-only survey: {survey_req}")
            try:
                findings = _run_survey(agent, instrument, n, sfx, survey_req, run_dir, surveys)
            except StopRequested:
                history.append("SUPERVISOR: stopped the task during the survey")
                return None
            planner.survey_notes.append(findings)
            history.append(f"SURVEY done ({tag})")
            continue  # plan again with the findings
        proto = plan_to_protocol(pred, instrument, n, text, rnd, rounds)
        for w in waived:  # waivers already granted for this task hold in every round
            proto.waive(w)
        task_cons = list(getattr(pred, "task_constraints", None) or [])
        waivers = [{"constraint": w.constraint, "reason": w.reason}
                   for w in (getattr(pred, "constraint_waivers", None) or []) if w.constraint.strip()]
        waivers = [w for w in waivers if w["constraint"] not in waived]
        yaml_file = None
        if proto.steps:
            yaml_file = f"protocol_{sfx}.yaml"
            (run_dir / yaml_file).write_text(proto.to_yaml(task_constraints_only=task_cons))
        _emit_plan(agent, n, text, pred, proto, frame, waivers, yaml_file, rnd, rounds)
        history.append(f"PLANNER ({tag}): {pred.reply}")
        agent.log(f"\n== Task {n}" + (f" refinement {rnd}/{rounds}" if rnd else "") + f": {text}\n"
                  f"   planner: {proto.name}: {pred.reply}"
                  + "".join(f"\n     {i}. [{s.id}] {s.title}" for i, s in enumerate(proto.steps, 1))
                  + "".join(f"\n     needs waiver: {w['constraint']} ({w['reason']})" for w in waivers))
        if not proto.steps:
            return None  # a question or a refusal: wait for the user's answer

        if waivers:  # ask BEFORE anything runs
            question = ("This protocol needs to break " + ("this constraint" if len(waivers) == 1 else
                        f"{len(waivers)} constraints") + ". Allow it for this task only?")
            try:
                ans = agent.ask_user(question, kind="waiver", step=tag, details=waivers)
            except StopRequested:
                history.append("SUPERVISOR: stopped the task while asked for a waiver")
                return None
            if ans["allowed"]:
                waived += [w["constraint"] for w in waivers]
                for w in waived:
                    proto.waive(w)
                (run_dir / yaml_file).write_text(proto.to_yaml(task_constraints_only=task_cons))
                history.append(f"SUPERVISOR: allowed breaking {waived}" + (f" ({ans['text']})" if ans["text"] else ""))
                break
            denied += [w["constraint"] for w in waivers]
            history.append(f"SUPERVISOR: denied breaking {denied}" + (f" ({ans['text']})" if ans["text"] else ""))
            if attempt == 1:
                agent.log("   the plan still needs a denied constraint: task not run")
                agent._emit("plan_rejected", task=n, reason="needs a constraint the supervisor did not allow")
                return None
            attempt += 1
            continue  # re-plan within the constraints
        break

    # ---- execute
    agent.protocol = proto
    bus.stop_requested.clear()
    calls0, cost0 = cost_fn()
    result = agent()
    calls1, cost1 = cost_fn()
    result.lm_calls, result.cost_usd = calls1 - calls0, cost1 - cost0
    report = write_report(result, run_dir, stem=sfx)
    agent._emit("run_end", passed=result.passed, steps_total=len(result.steps),
                steps_passed=sum(r.status == "passed" for r in result.steps), lm_calls=calls1,
                cost_usd=round(cost1, 4), duration_s=result.duration_s, task=n, round=rnd, rounds=rounds,
                report_markdown=result.report_markdown, report_path=str(report),
                report_file=report.name, json_file=f"run_{sfx}.json")
    history.append(summarize(result, f"RESULT ({tag})"))
    print_fn(f"Task {n}" + (f" refinement {rnd}/{rounds}" if rnd else "")
             + f": {'PASSED' if result.passed else 'FAILED'} | report: {report}")
    return result, proto


def run_task(agent: TEMOperatorAgent, planner: TaskPlanner, planner_lm, instrument: Instrument, bus: EventBus,
             run_dir: Path, history: list[str], n: int, text: str,
             cost_fn: Callable[[], tuple[int, float]], print_fn=print, rounds: int = 0,
             prior_attempts: list[str] | None = None, first_round: int = 0) -> RunResult | None:
    """Plan and execute a task; if it fails, refine the protocol and rerun it, up to `rounds` more times.

    prior_attempts/first_round: start from failures that happened elsewhere (e.g. a failed --protocol run)."""
    attempts = list(prior_attempts or [])
    waived: list[str] = []
    final, rnd = None, first_round
    for rnd in range(first_round, rounds + 1):
        out = _plan_and_run(agent, planner, planner_lm, instrument, bus, run_dir, history, n, text, cost_fn,
                            print_fn, rnd, rounds, attempts, waived)
        if out is None:      # no plan (question / refusal / denied waiver): nothing to refine
            break
        result, proto = out
        final = result
        if result.passed:
            break
        if _stopped_by_user(result):
            agent.log("   task stopped by the supervisor: no refinement")
            break
        attempts.append(failure_digest(proto, result, rnd))
        if rnd < rounds:
            agent.log(f"   task {n} failed -> refinement round {rnd + 1}/{rounds}")
            agent._emit("refine", task=n, round=rnd + 1, rounds=rounds, analysis=attempts[-1])
    agent._emit("task_end", task=n, request=text, ran=final is not None,
                passed=bool(final and final.passed), rounds_used=rnd if final is not None else 0, rounds=rounds)
    return final


def task_session(agent: TEMOperatorAgent, planner: TaskPlanner, planner_lm, instrument: Instrument,
                 bus: EventBus, run_dir: Path, history: list[str], cost_fn: Callable[[], tuple[int, float]],
                 exit_when_idle: bool = False, print_fn=print, refine_rounds: int = 0,
                 pending: list[tuple[str, str, dict]] | None = None) -> dict[int, RunResult | None]:
    """Take tasks from the bus until the user ends the session (button, 'quit', Ctrl+C), or, with
    exit_when_idle, until the queued tasks are done. Returns {task number: final result, or None if not run}."""
    results: dict[int, RunResult | None] = {}
    pending = list(pending or [])   # processed before the bus queue (e.g. refining a failed --protocol run)
    n = 0
    while True:
        bus.stop_requested.clear()
        bus.paused.clear()
        while not bus.notes.empty():  # operator notes that arrived while idle are stale
            bus.notes.get_nowait()
        if bus.tasks.empty() and not pending:
            agent._emit("session_idle", tasks_done=n, refine_rounds=refine_rounds)
            if not exit_when_idle:
                print_fn("\nReady for a task: type it in the live console (or here; 'quit' to end).")
        try:
            kind, text, opts = pending.pop(0) if pending else _next_task(bus, exit_when_idle)
        except KeyboardInterrupt:
            break
        if kind == "end":
            break
        n += 1
        history.append(f"USER (task {n}): {text}")
        result = run_task(agent, planner, planner_lm, instrument, bus, run_dir, history, n, text, cost_fn, print_fn,
                          rounds=opts.get("rounds", refine_rounds), prior_attempts=opts.get("prior_attempts"),
                          first_round=opts.get("first_round", 0))
        results[n] = result
        time.sleep(0.1)

    agent._emit("session_end", tasks_done=n)
    return results
