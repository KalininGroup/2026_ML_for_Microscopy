"""The TEM operator agent: perceive (screenshot) -> decide (DSPy + Claude) -> act (mouse/keyboard) -> verify."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import dspy
from PIL import ImageChops, ImageStat

from .env import TEMTwinEnv
from .live import EventBus, StopRequested
from .protocol import Protocol, Step
from .signatures import Action, OperateStep, VerifyStep, WriteReport

# Keys that would reload/close the page or quit the twin are refused by the harness.
BLOCKED_KEYS = {"f5", "f10", "control+r", "ctrl+r", "control+w", "ctrl+w", "alt+f4", "control+shift+r"}
MAX_ZOOMS_PER_STEP = 8
MAX_ASKS_PER_STEP = 3

# Repetition guard. Calibrated on stored runs: passing steps repeat one control at most 4 times in a row (learn the
# step size, then press in groups); the failures repeated a toggle 6 times and EXPOSURE + 5 times.
REPEAT_WARN = 3        # identical actions in a row: ask the operator to check its progress
REPEAT_MAX = 5         # the 5th identical action in a row is refused
NO_EFFECT = 0.002      # mean |change| of a 168x105 grey thumbnail below which an action changed nothing visible
TOGGLE_MIN, TOGGLE_RATIO = 0.05, 0.3   # big change, yet the screen is back where it was two actions ago


def _thumb(img):
    return img.convert("L").resize((168, 105))


def _diff(a, b) -> float:
    return ImageStat.Stat(ImageChops.difference(a, b)).mean[0] / 255.0


def _signature(a: Action):
    """What makes two actions 'the same' (repeat count ignored; coordinates to within ~12 px)."""
    if a.kind in ("click", "double_click", "right_click", "scroll", "move"):
        return (a.kind, round((a.x or 0) / 12), round((a.y or 0) / 12))
    if a.kind == "drag":
        return (a.kind, round((a.x or 0) / 12), round((a.y or 0) / 12), round((a.x2 or 0) / 12), round((a.y2 or 0) / 12))
    if a.kind in ("key", "type"):
        return (a.kind, (a.key or a.text or "").lower())
    return None                    # zoom, wait, step_done, ask_user: inspection, never "repeated"


class RepeatGuard:
    """Notices an operator stuck on one action within a step.

    For every executed action it measures, on the next screenshot, how much the screen changed (d1) and whether the
    screen is back to the state before the previous action (d2: a toggle undoing itself). Rules:
      * no effect: the same action twice with no visible change -> the third is refused;
      * toggling:  the same action keeps flipping the screen between two states (twice) -> the next is refused;
      * count:     REPEAT_WARN identical actions -> a warning; the REPEAT_MAX-th identical action is refused.
    Inspection actions (zoom, wait, step_done, ask_user) neither count nor break a streak."""

    def __init__(self):
        self.acts: list[dict] = []
        self.warned: set = set()

    def observe(self, thumb):
        if self.acts and self.acts[-1]["d1"] is None:
            last = self.acts[-1]
            last["d1"] = _diff(thumb, last["before"])
            if len(self.acts) >= 2:
                last["d2"] = _diff(thumb, self.acts[-2]["before"])

    def record(self, a: Action, thumb_before):
        sig = _signature(a)
        if sig is not None:
            self.acts.append(dict(sig=sig, desc=f"{_fmt_action(a)} on '{a.target}'", before=thumb_before, d1=None,
                                  d2=None, start=len(self.acts)))

    def _run(self, sig=None):
        if not self.acts:
            return []
        sig = sig or self.acts[-1]["sig"]
        run = []
        for e in reversed(self.acts):
            if e["sig"] != sig:
                break
            run.append(e)
        return run[::-1]

    @staticmethod
    def _toggles(run):
        return sum(1 for e in run[1:] if e["d1"] is not None and e["d2"] is not None
                   and e["d1"] > TOGGLE_MIN and e["d2"] < TOGGLE_RATIO * e["d1"])

    def check(self, a: Action) -> str | None:
        """Reason to refuse `a`, or None."""
        sig = _signature(a)
        if sig is None or not self.acts or self.acts[-1]["sig"] != sig:
            return None
        run, n = self._run(sig), len(self._run(sig))
        desc = run[-1]["desc"]
        if n >= 2 and all(e["d1"] is not None and e["d1"] < NO_EFFECT for e in run[-2:]):
            return (f"REFUSED: {desc} was done twice with no visible change on screen. It misses its target or "
                    f"the control is at its limit: re-aim (zoom first), use another control, or use step_failed.")
        if self._toggles(run) >= 2:
            return (f"REFUSED: {desc} keeps flipping the screen between the same two states. You cannot see both at "
                    f"once: decide which state this step needs, read and record what you need in the other state "
                    f"(put values in `readouts`), and switch only once.")
        if a.kind in ("scroll", "move") and run[-1]["d1"] is not None and run[-1]["d1"] >= NO_EFFECT:
            return None            # scrolling through a long panel that keeps changing is exploration, not a repeat
        if n >= REPEAT_MAX - 1:
            return (f"REFUSED: {desc} {n} times in a row without reaching the goal. Change approach: another "
                    f"control or direction, re-read the instruction and the UI guide, ask_user, or step_failed.")
        return None

    def warning(self) -> str | None:
        """A one-time hint after the latest observation, or None."""
        run = self._run()
        if not run:
            return None
        key, n, desc = run[0]["start"], len(run), run[-1]["desc"]
        last = run[-1]
        if last["d1"] is not None and last["d1"] < NO_EFFECT and (key, "noeffect", n) not in self.warned:
            self.warned.add((key, "noeffect", n))
            return (f"Note: your last action ({desc}) changed nothing visible on screen. It probably missed its "
                    f"target or the control is at its limit: re-aim (zoom first) rather than repeating it.")
        if self._toggles(run) >= 1 and (key, "toggle") not in self.warned:
            self.warned.add((key, "toggle"))
            return (f"Note: {desc} toggles the screen between two states (two presses brought it back). You cannot "
                    f"see both states at once: read and record values in one state, then switch once.")
        if n >= REPEAT_WARN and run[-1]["sig"][0] not in ("scroll", "move") and (key, "count") not in self.warned:
            self.warned.add((key, "count"))
            return (f"Note: you have done {desc} {n} times in a row. Before doing it again, check against the success "
                    f"criterion whether the last ones brought you closer. If not, change approach (another control "
                    f"or direction, a different step size, re-read the UI guide, ask_user or step_failed). "
                    f"A {REPEAT_MAX}th identical action in a row is refused.")
        return None


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def missing_readouts(required: list[str], readouts: dict) -> list[str]:
    """Required readout names not reported (a name matches a reported key if either contains the other)."""
    have = [_norm(k) for k, v in readouts.items() if str(v).strip()]
    return [r for r in required if not any(_norm(r) in h or h in _norm(r) for h in have if h)]
HISTORY_WINDOW = 14


@dataclass
class ActionLog:
    n: int
    t: float
    frame: str | None
    observation: str
    plan: str
    action: dict
    result: str
    reasoning: str = ""
    readouts: dict = field(default_factory=dict)
    zoom_frame: str | None = None


@dataclass
class StepRecord:
    id: str
    title: str
    status: str = "pending"            # passed | failed | skipped
    actions_used: int = 0
    zooms_used: int = 0
    readouts: dict = field(default_factory=dict)
    verifier: dict = field(default_factory=dict)
    verifier_attempts: int = 0
    log: list[ActionLog] = field(default_factory=list)
    final_frame: str | None = None
    duration_s: float = 0.0
    note: str = ""
    asks: list[dict] = field(default_factory=list)   # questions to the supervisor (constraint waivers) + answers


@dataclass
class RunResult:
    protocol: str
    passed: bool
    steps: list[StepRecord]
    report_markdown: str = ""
    run_dir: str | None = None
    duration_s: float = 0.0
    lm_calls: int = 0
    cost_usd: float = 0.0


def _fmt_action(a: Action) -> str:
    k = a.kind
    if k in ("click", "double_click", "right_click"):
        return f"{k}({a.x},{a.y})" + (f" x{a.repeat}" if (a.repeat or 1) > 1 else "")
    if k in ("drag", "zoom"):
        return f"{k}({a.x},{a.y})->({a.x2},{a.y2})"
    if k == "scroll":
        return f"scroll({a.x},{a.y}, notches={a.notches})"
    if k == "move":
        return f"move({a.x},{a.y})"
    if k == "key":
        return f"key({a.key})" + (f" x{a.repeat}" if (a.repeat or 1) > 1 else "")
    if k == "type":
        return f"type({a.text!r})"
    if k == "wait":
        return f"wait({a.seconds}s)"
    return k


def execute(env: TEMTwinEnv, a: Action) -> str:
    """Translate one Action into mouse/keyboard events. Returns a short result string."""
    k = a.kind
    if k == "click":
        return env.click(a.x, a.y, "left", a.repeat).message
    if k == "right_click":
        return env.click(a.x, a.y, "right", a.repeat).message
    if k == "double_click":
        return env.double_click(a.x, a.y).message
    if k == "drag":
        return env.drag(a.x, a.y, a.x2, a.y2).message
    if k == "scroll":
        return env.scroll(a.x, a.y, a.notches if a.notches is not None else 3).message
    if k == "move":
        return env.move(a.x, a.y).message
    if k == "key":
        if (a.key or "").lower().replace(" ", "") in BLOCKED_KEYS:
            return f"REFUSED: key {a.key} would reload/quit the microscope"
        return env.key(a.key, a.repeat).message
    if k == "type":
        return env.type_text(a.text or "").message
    if k == "wait":
        return env.wait(a.seconds if a.seconds is not None else 1.0).message
    raise ValueError(f"not an executable action: {k}")


class TEMOperatorAgent(dspy.Module):
    """Executes a Protocol on the TEM twin using only screenshots and input events.

    Roles (each may use its own LM):
      operator  - dspy.Predict(OperateStep): picks one UI action per screenshot
      verifier  - dspy.ChainOfThought(VerifyStep): independently checks each step from a fresh screenshot
      reporter  - dspy.Predict(WriteReport): writes the final narrative report
    """

    def __init__(self, env: TEMTwinEnv, protocol: Protocol, operator_lm=None, verifier_lm=None,
                 reporter_lm=None, log: Callable[[str], None] = print, run_dir: str | Path | None = None,
                 bus: EventBus | None = None):
        super().__init__()
        self.env = env
        self.protocol = protocol
        self.operator_lm, self.verifier_lm, self.reporter_lm = operator_lm, verifier_lm, reporter_lm
        self.operate = dspy.Predict(OperateStep)  # OperateStep has an explicit `reasoning` field
        self.check = dspy.ChainOfThought(VerifyStep)
        self.write_report = dspy.Predict(WriteReport)
        self._print = log
        self.bus = bus
        self.current_role = "operator"   # which role the LM is currently speaking for (for streamed deltas)
        self.current_step: str | None = None
        self.run_dir = Path(run_dir) if run_dir else None
        self._trace = (self.run_dir / "trace.jsonl").open("a") if self.run_dir else None

    # ------------------------------------------------------------------ helpers
    def _emit(self, kind: str, **data):
        """Single sink for events: trace.jsonl (for reports/replay) and the live console bus."""
        if self._trace:
            self._trace.write(json.dumps({**data, "kind": kind, "ts_unix": round(time.time(), 3)}, default=str) + "\n")
            self._trace.flush()
        if self.bus is not None:
            self.bus.publish(kind, **data)

    def log(self, text: str):
        self._print(text)
        self._emit("log", text=text, step=self.current_step)

    def _checkpoint(self) -> str:
        """Honour supervisor pause/stop; return any supervisor notes as operator feedback."""
        if self.bus is None:
            return ""
        notes = self.bus.checkpoint()
        for n in notes:
            self.log(f"   supervisor note -> operator: {n}")
        return " ".join(f"SUPERVISOR NOTE (a human expert watching you; follow it): {n}" for n in notes)

    def _rel(self, p) -> str | None:
        if p is None:
            return None
        return str(Path(p).relative_to(self.run_dir)) if self.run_dir else str(p)

    def _ctx(self, lm):
        return dspy.context(lm=lm) if lm is not None else dspy.context()

    # ------------------------------------------------------------------ supervisor questions
    def ask_user(self, question: str, kind: str = "permission", constraint: str = "", step: str | None = None,
                 details: list | None = None) -> dict:
        """Ask the human supervisor a yes/no question and wait. Returns {'allowed': bool, 'text': str}.

        Without anyone to answer (no console and no terminal) the answer is always 'denied'."""
        qid = f"q{int(time.time() * 1000)}"
        self._emit("ask", id=qid, ask_kind=kind, step=step, question=question, constraint=constraint,
                   details=details or [], frame=self._rel(self.env.last.path) if self.env.last else None)
        self.log(f"   ? supervisor asked: {question}" + (f" [constraint: {constraint}]" if constraint else ""))
        if self.bus is None or not self.bus.can_answer:
            ans = {"id": qid, "allowed": False, "text": "no supervisor available (non-interactive run): denied"}
        else:
            self.bus.pending_ask = {"id": qid, "question": question}
            try:
                ans = self.bus.wait_answer(qid)
            finally:
                self.bus.pending_ask = None
        self._emit("answer", id=qid, step=step, allowed=ans["allowed"], text=ans["text"])
        self.log(f"   supervisor {'ALLOWED' if ans['allowed'] else 'DENIED'}" + (f": {ans['text']}" if ans["text"] else ""))
        return ans

    # ------------------------------------------------------------------ verification
    def verify_step(self, step: Step, claim: str, box: tuple | None) -> dict:
        obs = self.env.observe(tag=f"{step.id}_verify")
        evidence_img = None
        if box and all(v is not None for v in box):
            try:
                evidence_img, _ = self.env.zoom(*box)
            except ValueError:
                evidence_img = None
        self.current_role = "verifier"
        self._emit("thinking", role="verifier", step=step.id, frame=self._rel(obs.path),
                   evidence_frame=self._rel(self.env.last.zoom_path) if evidence_img is not None else None)
        with self._ctx(self.verifier_lm):
            v = self.check(
                step=step.brief(with_record=False), success_criteria=step.success, operator_claim=claim,
                screenshot=dspy.Image(obs.annotated),
                evidence_view=dspy.Image(evidence_img) if evidence_img is not None else None,
            )
        result = {"verified": bool(v.verified), "evidence": v.evidence, "issue": v.issue,
                  "readouts": v.readouts or {}, "reasoning": getattr(v, "reasoning", ""),
                  "frame": self._rel(obs.path)}
        self._emit("verify", step=step.id, **result)
        self.log(f"   VERIFY {'PASS' if result['verified'] else 'FAIL'}: {v.evidence[:200]}"
                 + ("" if result["verified"] else f" | issue: {v.issue[:200]}"))
        return result

    # ------------------------------------------------------------------ one step
    def run_step(self, step: Step) -> StepRecord:
        rec = StepRecord(id=step.id, title=step.title)
        t0 = time.time()
        history: list[str] = []
        feedback = ""
        zoom_img, zoom_box = None, "none"
        guard = RepeatGuard()
        self.current_step = step.id
        self._emit("step_start", step=step.id, title=step.title, instruction=step.instruction.strip(),
                   success=step.success.strip(), max_actions=step.max_actions)
        self.log(f"\n== Step [{step.id}] {step.title}")

        while rec.actions_used < step.max_actions:
            note = self._checkpoint()
            if note:
                feedback = (feedback + " " + note).strip()
            obs = self.env.observe(tag=step.id)
            thumb = _thumb(obs.image)
            guard.observe(thumb)
            hint = guard.warning()
            if hint:
                feedback = (feedback + " " + hint).strip()
                self._emit("guard", step=step.id, text=hint)
            self.current_role = "operator"
            self._emit("thinking", role="operator", step=step.id, frame=self._rel(obs.path),
                       zoom_frame=self._rel(self.env.last_zoom_path) if zoom_img is not None else None)
            hist_text = "\n".join(history[-HISTORY_WINDOW:]) or "(no actions yet in this step)"
            try:
                with self._ctx(self.operator_lm):
                    pred = self.operate(
                        protocol=self.protocol.overview(), ui_guide=self.protocol.ui_guide,
                        current_step=step.brief(), success_criteria=step.success,
                        history=hist_text, feedback=feedback or "(none)",
                        screenshot=dspy.Image(obs.annotated),
                        zoom_view=dspy.Image(zoom_img) if zoom_img is not None else None,
                        zoom_box=zoom_box,
                    )
            except Exception as e:  # unparsable answer / CLI failure: tell the operator and retry
                rec.actions_used += 1
                feedback = f"Your previous answer could not be used ({type(e).__name__}: {str(e)[:300]}). " \
                           "Answer again with all output fields."
                self.log(f"   ! operator error: {e}")
                self._emit("operator_error", step=step.id, error=str(e))
                continue

            a: Action = pred.action
            rec.readouts.update({k: str(v) for k, v in (pred.readouts or {}).items()})
            zoom_img, zoom_box, feedback = None, "none", ""
            zoom_frame = None
            n = len(rec.log) + 1
            self.log(f" {n:>2}. {_fmt_action(a):<34} | {pred.observation[:150]}")

            if a.kind == "zoom":
                rec.zooms_used += 1
                if rec.zooms_used > MAX_ZOOMS_PER_STEP:
                    feedback = "Zoom budget for this step is used up; act on the full screenshot."
                    result = "refused (zoom budget)"
                else:
                    try:
                        zoom_img, scale = self.env.zoom(a.x, a.y, a.x2, a.y2)
                        zoom_frame = self._rel(self.env.last_zoom_path)
                        zoom_box = f"({a.x},{a.y})-({a.x2},{a.y2}) magnified {scale:.1f}x; rulers show full-screen coords"
                        result = "zoom view attached"
                    except (ValueError, TypeError) as e:
                        result = f"zoom error: {e}"
                        feedback = result
            elif a.kind == "step_done" and missing_readouts(step.record, rec.readouts):
                miss = missing_readouts(step.record, rec.readouts)
                result = "refused: required readouts not reported: " + ", ".join(miss)
                feedback = (f"step_done refused: this step must report {', '.join(miss)} in `readouts`. Bring the "
                            f"window state where they are legible, read them, report them in `readouts`, then return "
                            f"to the state the success criterion needs.")
                rec.actions_used += 1
            elif a.kind == "step_done":
                if step.hold_s:
                    self.env.wait(step.hold_s)
                if not step.verify:
                    rec.status, result = "passed", "accepted (informational step)"
                else:
                    rec.verifier_attempts += 1
                    v = self.verify_step(step, claim=pred.observation, box=(a.x, a.y, a.x2, a.y2))
                    rec.verifier = v
                    rec.readouts.update({k: str(val) for k, val in v["readouts"].items()})
                    if v["verified"]:
                        rec.status, result = "passed", "verified"
                    else:
                        result = f"verifier rejected: {v['issue']}"
                        feedback = f"The independent verifier did NOT confirm the step. Evidence: {v['evidence']}. " \
                                   f"Issue: {v['issue']}"
                        rec.actions_used += 1  # rejected claims consume budget so the loop terminates
            elif a.kind == "ask_user":
                constraint = (a.constraint or "").strip()
                if len(rec.asks) >= MAX_ASKS_PER_STEP:
                    result = "refused (question budget for this step is used up)"
                    feedback = "You cannot ask the supervisor again in this step. Stay within the constraints or use step_failed."
                else:
                    ans = self.ask_user(a.text or f"May I break this constraint: {constraint}?",
                                        constraint=constraint, step=step.id)
                    rec.asks.append({"question": a.text, "constraint": constraint, "allowed": ans["allowed"],
                                     "answer": ans["text"]})
                    comment = f" Supervisor's comment: {ans['text']}" if ans["text"] else ""
                    if ans["allowed"]:
                        self.protocol.waive(constraint or (a.text or ""))
                        result = "supervisor ALLOWED" + (f" ({ans['text']})" if ans["text"] else "")
                        feedback = (f"The supervisor ALLOWED you to break this constraint for this task: "
                                    f"'{constraint or a.text}'.{comment} Proceed carefully, then return to the protocol.")
                    else:
                        result = "supervisor DENIED" + (f" ({ans['text']})" if ans["text"] else "")
                        feedback = (f"The supervisor DENIED breaking: '{constraint or a.text}'.{comment} Stay within the "
                                    f"constraint: find another way to reach the goal, or use step_failed.")
            elif a.kind == "step_failed":
                rec.status, result = "failed", "operator gave up"
                rec.note = pred.observation
            elif (why := guard.check(a)):
                result, feedback = why, why
                rec.actions_used += 1      # refusals consume budget so a stuck operator still terminates
                self._emit("guard", step=step.id, text=why)
            else:
                try:
                    result = execute(self.env, a)
                except (ValueError, TypeError) as e:
                    result = f"ERROR: {e}"
                    feedback = f"Action rejected by the harness: {e}"
                guard.record(a, thumb)
                rec.actions_used += 1
                self.env.settle()

            history.append(f"{n}. {_fmt_action(a)} on '{a.target}' -> {result}"
                           + (f" (expected: {a.expect})" if a.expect else ""))
            entry = ActionLog(n=n, t=obs.t, frame=self._rel(obs.path), observation=pred.observation,
                              plan=pred.plan, action=a.model_dump(exclude_none=True), result=result,
                              reasoning=getattr(pred, "reasoning", "") or "",
                              readouts={k: str(v) for k, v in (pred.readouts or {}).items()},
                              zoom_frame=zoom_frame)
            rec.log.append(entry)
            self._emit("action", step=step.id, **asdict(entry))
            if rec.status in ("passed", "failed"):
                break

        if rec.status == "pending":  # budget exhausted: one last independent check
            self.log("   action budget exhausted -> final verification")
            if step.verify:
                rec.verifier_attempts += 1
                v = self.verify_step(step, claim="(budget exhausted) " + (history[-1] if history else ""), box=None)
                rec.verifier = v
                rec.status = "passed" if v["verified"] else "failed"
            else:
                rec.status = "failed"
            rec.note = rec.note or "action budget exhausted"

        last = self.env.observe(tag=f"{step.id}_end")
        rec.final_frame = self._rel(last.path)
        rec.duration_s = round(time.time() - t0, 1)
        self.log(f"   -> {rec.status.upper()} ({rec.actions_used} actions, {rec.zooms_used} zooms, {rec.duration_s}s)")
        self._emit("step_end", step=step.id, status=rec.status, readouts=rec.readouts,
                   actions_used=rec.actions_used, duration_s=rec.duration_s, note=rec.note,
                   final_frame=rec.final_frame)
        return rec

    # ------------------------------------------------------------------ whole protocol
    def forward(self, only_steps: list[str] | None = None) -> RunResult:
        t0 = time.time()
        records: list[StepRecord] = []
        aborted = ""
        steps = [s for s in self.protocol.steps if not only_steps or s.id in only_steps]
        self._emit("run_start", protocol=self.protocol.name, objective=self.protocol.objective.strip(),
                   steps=[{"id": s.id, "title": s.title} for s in steps],
                   run_dir=str(self.run_dir) if self.run_dir else None)
        for step in steps:
            if aborted:
                records.append(StepRecord(id=step.id, title=step.title, status="skipped", note=aborted))
                self._emit("step_end", step=step.id, status="skipped", note=aborted)
                continue
            try:
                rec = self.run_step(step)
            except StopRequested:
                rec = StepRecord(id=step.id, title=step.title, status="failed", note="stopped by supervisor")
                self._emit("step_end", step=step.id, status="failed", note=rec.note)
                self.log("   STOP requested by supervisor")
                aborted = "skipped: run stopped by supervisor"
                records.append(rec)
                continue
            records.append(rec)
            if rec.status != "passed" and step.critical:
                self.log(f"   critical step '{step.id}' failed -> aborting remaining steps")
                aborted = "skipped after a critical failure"
        self.current_step = None

        passed = all(r.status == "passed" for r in records)
        result = RunResult(protocol=self.protocol.name, passed=passed, steps=records,
                           run_dir=str(self.run_dir) if self.run_dir else None,
                           duration_s=round(time.time() - t0, 1))
        result.report_markdown = self._narrative(result)
        return result

    def _narrative(self, result: RunResult) -> str:
        compact = [{
            "id": r.id, "title": r.title, "status": r.status, "actions_used": r.actions_used,
            "readouts": r.readouts, "verifier_evidence": r.verifier.get("evidence"),
            "verifier_issue": r.verifier.get("issue"), "note": r.note,
            "actions": [f"{x.n}. {x.action.get('kind')} {x.action.get('target', '')} -> {x.result}" for x in r.log],
        } for r in result.steps]
        self.current_role = "reporter"
        self._emit("thinking", role="reporter", step=None, frame=None)
        try:
            with self._ctx(self.reporter_lm):
                return self.write_report(protocol=self.protocol.overview(),
                                         step_records=json.dumps(compact, indent=1)).report_markdown
        except Exception as e:
            self.log(f"   ! report writer failed: {e}")
            return f"_(narrative unavailable: {e})_"
