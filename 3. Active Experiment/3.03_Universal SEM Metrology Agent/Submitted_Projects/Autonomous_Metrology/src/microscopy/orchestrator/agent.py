"""Claude agent mode: Claude decides WHAT to do next; module code does the work and makes every number.

    from microscopy.orchestrator.agent import run_agent
    result = run_agent(inst, briefing)                       # dry run, real Claude (needs ANTHROPIC_API_KEY)
    result = run_agent(inst, briefing, llm=ScriptedLLM(...))  # offline

Design (docs/COMPETITION.md + README "Claude agent"):
- Manual tool loop on the Messages API (not the SDK tool runner): every call is traced and the
  submit goes through a human approval gate.
- Tools are the modules' public functions (align.autofocus, locate.find_candidates, measure.measure_feature,
  run_stage, ...). Owners improve the tools; the agent picks up the improvement automatically.
- Claude never invents the measured value: it can only propose an ACCEPTED value (Tools.candidates):
  a run_stage('measure') value, or two good=true measure_feature readings at the same view that agree within
  the tolerance. The submitted number is the accepted value itself, never Claude's copy of it.
- No LLM turn where the answer is already decided: the scripted align -> locate -> measure run before the first
  call (config.AGENT_PRELUDE), and a value the rules accept outright (Tools.auto_propose) ends the run at once.
- Scored time (the server's run clock) counts. Hard stops: config.SUBMIT_DEADLINE_S and config.LLM_MAX_TURNS; heavy
  tools are refused when they could run past the action budget or the deadline. On a stop, a refusal or an API
  error the run falls back to the best-supported value, else the scripted measure stage.
- Everything ends in orchestrator.finalize (the only place that submits).
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from microscopy import align, challenges, config, locate, measure, trace
from microscopy.imaging import view8
from microscopy.instrument import Instrument
from microscopy.instrument.panel import parse_panel
from microscopy.orchestrator import Confirm, elapsed_s, fallback_result, finalize, valid_answer
from microscopy.orchestrator.llm import LLM
from microscopy.types import Briefing, Result

CASSETTE_DIR = Path(__file__).with_name("cassettes")
WRITE_BUDGET = 180
DEADLINE_MARGIN_S = 30.0
MIN_WRITES_LEFT = 10  # stop calling Claude below this: the submit itself is a write
WARN_TURNS_LEFT = 6  # tell Claude to propose when this few turns remain...
WARN_WRITES_LEFT = 45  # ...or this few actions (a scripted measure takes ~20-40)
# Per-tool worst-case actions and seconds (the refusal rule): config.TOOL_WRITES, config.TOOL_SECONDS.
# A scripted measure with every quality gate passed is proposed at once. Live: confidence 1.0 was right
# (um-lens-diameter, submitted at 98 s, 785 points); 0.83 (um-asic-m3-width) and 0.67 (um-asic-m1-width) were wrong.
CONFIDENT_STAGE = 1.0
# Live: no run got a right value after 3 rejected measure_feature readings in a row (um-asic-pad: 8 in a row while
# changing detector/spot/dwell; um-tilt-height: 8, then one good=true reading that was wrong); the solved runs never
# had more than 1 between scripted measures / refocus, which reset the count.
MAX_REJECTED_IN_A_ROW = 3
# Live: the only run with more than 3 scripted measures (um-tilt-height, 5 calls) got the same failure every time.
MAX_MEASURE_STAGES = 3
# Live: 6 runs asked for a second refocus; none got a right answer after it. Of the 3 that ran, um-pic-grating-pitch
# (137 s) and um-lens-period (143 s) used up the 180 actions and never submitted, and um-tilt-height's (215 s) returned
# the first one's settings (focus 9.084 vs 9.076 mm, stigY 0.332 vs 0.322). Refocus was 48 % of all tool time.
AUTO_PROPOSE_MIN_CONFIDENCE = 0.5  # see Tools.auto_propose
MAX_REFOCUS = 1
SETTABLE = {"focus", "stigX", "stigY", "mag", "srot", "rot", "tilt", "res", "dwell", "contrast", "brightness",
            "gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY", "spot", "detector"}

SYSTEM = """You operate a scanning electron microscope (a simulator) to measure one feature of a specimen.
The task text says what to measure. The run is scored: score = 1000 * q * exp(-t / 500 s), where t is wall-clock
time since the start (your thinking counts), q drops from 1 to 0.5 as the relative error approaches the tolerance,
and a wrong answer scores 0. There is exactly one submission.

The microscope starts badly misaligned (gun, aperture, stigmation), defocused, tilted and rotated, with the stage
away from the target. Automatic alignment procedures are locked. The tools wrap tested code: use them, prefer the
coarse ones (run_stage, autofocus, align_column) and look at images only when a decision needs it.

Numbers come from tools, never from your own estimate of an image. Only accepted values can be submitted: a
run_stage("measure") value, or a measure_feature value with good=true repeated at the same view (two good readings
agreeing within the tolerance). good=true on one frame is not proof; never average readings that disagree.
When run_stage("measure") passes all gates (confidence 1.0) or two independent readings agree, the run proposes
that value by itself and ends.

run_stage("measure") may set scan rotation (srot) to make lines run upright: that is on purpose, leave it.
A reading at another view (mag, srot, stage, tilt) is not a re-check of an earlier number.

propose_submit ends the run, so call it once, as soon as you are reasonably sure or when time is short. Keep your
text to one short sentence per turn: it is shown live to the team and judges as the reason for each action."""


def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


TOOLS: list[dict] = [
    {"name": "get_state", "description": "Readouts that matter now: mag, pixel size, focus, stage, tilt, scan "
     "rotation, vacuum/beam, alignment meters (gun_pct target 100, wobble_px target 0, stig_shift_px target 0), "
     "time used and writes left.", "input_schema": _schema({})},
    {"name": "acquire_view", "description": "Scan one frame and return it as an image (downscaled) plus its "
     "mag and pixel size. Costs time; use when you need to see.", "input_schema": _schema({})},
    {"name": "set_controls", "description": "Set instrument controls in SI units (m, rad). Allowed keys: "
     + ", ".join(sorted(SETTABLE)) + ". Each call costs one write (budget 180).",
     "input_schema": _schema({"values": {"type": "object", "description": "control -> value"}}, ["values"])},
    {"name": "move_to", "description": "Move the stage to x, y in metres (range +/- 6e-4). Image offsets map to "
     "stage x, y only at srot 0.",
     "input_schema": _schema({"x": {"type": "number"}, "y": {"type": "number"}}, ["x", "y"])},
    {"name": "ensure_imaging", "description": "Pump the chamber and switch the beam on if needed.",
     "input_schema": _schema({})},
    {"name": "align_column", "description": "Align gun, aperture and stigmator centre; returns the meters.",
     "input_schema": _schema({})},
    {"name": "autofocus", "description": "Focus sweep at the current view; returns the sharpness score.",
     "input_schema": _schema({})},
    {"name": "refocus", "description": "Focus and remove astigmatism for the current view: a wide stigY sweep at a "
     "30 um view (read as two line foci), then focus and a fine stig check here. Use when a frame under 30 um "
     "looks smeared or measure_feature reports good=false. Slow: up to 30 actions; once per run. Returns focus, stigX, "
     "stigY.",
     "input_schema": _schema({})},
    {"name": "find_candidates", "description": "Scan a frame and return up to k likely target positions "
     "(pixel and the stage x, y that would centre each, with a score). Sets srot to 0 first if it is not.",
     "input_schema": _schema({"k": {"type": "integer", "minimum": 1, "maximum": 10}}, ["k"])},
    {"name": "run_stage", "description": "Run a whole scripted stage: 'align' (column + focus), 'locate' "
     "(search the stage and centre the target), 'measure' (zoom and measure; at most 3 per run). Returns answer, "
     "confidence (share of quality gates passed), why, and the view it left.",
     "input_schema": _schema({"name": {"type": "string", "enum": ["align", "locate", "measure"]}}, ["name"])},
    {"name": "measure_feature", "description": "Scan a frame at the current view and measure the task's quantity "
     "in it with the challenge's own method, or generic edges otherwise. Returns value (SI or ratio), samples, "
     "spread, details.good, reject_reason when rejected, and whether the value is accepted. To re-check "
     "run_stage('measure'), call it right after without changing any control.", "input_schema": _schema({})},
    {"name": "ask_human", "description": "Ask the operator a short question (costs wall-clock time). Use rarely.",
     "input_schema": _schema({"question": {"type": "string"}}, ["question"])},
    {"name": "propose_submit", "description": "Final answer. value: null for the best-supported accepted value, "
     "or a number within the tolerance of an accepted value (that accepted value is submitted). confidence: 0-1, "
     "your probability the value is within tolerance. Ends the run.",
     "input_schema": _schema({"value": {"type": ["number", "null"]}, "confidence": {"type": "number"},
                              "why": {"type": "string"}}, ["value", "confidence", "why"])},
]


def _png_b64(img) -> str:
    buf = io.BytesIO()
    Image.fromarray(view8(img, config.LLM_IMAGE_MAX_PX)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _agree(a: float, b: float, tol: float) -> bool:
    """Two readings agree when they differ by at most the challenge tolerance (relative)."""
    return abs(a - b) <= tol * max(abs(a), abs(b))


def _view_key(c: dict) -> tuple:
    """What makes two frames "the same view": mag, scan rotation, stage position and tilt (rounded)."""
    def f(k: str, nd: int) -> float:
        try:
            return round(float(c.get(k) or 0.0), nd)
        except (TypeError, ValueError):
            return 0.0

    mag = float(c.get("mag") or 0.0)
    return (float(f"{mag:.4g}"), f("srot", 3), f("stageX", 8), f("stageY", 8), f("tilt", 3))


class Tools:
    """Executes tool calls against the instrument. Every result is JSON text, or text + image blocks."""

    def __init__(self, inst: Instrument, briefing: Briefing, ask: Callable[[str], str] | None):
        self.inst, self.briefing, self.ask = inst, briefing, ask
        self.spec = challenges.spec_for(briefing)
        self.seq = 0  # order of readings, so ties go to the latest
        self.stage_values: list[dict] = []  # finite run_stage('measure') answers: {value, confidence, view, seq}
        self.readings: list[dict] = []  # measure_feature good=true readings: {value, view, seq}; good=false never kept
        self.last_stage: dict | None = None  # last scripted measure result: the context= for measure_feature
        self.stage_view: tuple | None = None  # the view the last scripted measure left
        self.rejected_in_a_row = 0
        self.measure_stages = 0
        self.refocuses = 0
        self.proposal: dict | None = None

    # ---- what may be submitted ------------------------------------------------
    def _repeats(self) -> list[dict]:
        """Groups of >= 2 good readings at one view that all agree within the tolerance (never disagreeing ones)."""
        tol, out, seen = self.spec.tolerance, [], set()
        for r in self.readings:
            group = [x for x in self.readings if x["view"] == r["view"] and x["value"] >= r["value"]
                     and _agree(x["value"], r["value"], tol)]  # window from r up: every pair agrees
            ids = frozenset(x["seq"] for x in group)
            if len(group) >= 2 and ids not in seen:
                seen.add(ids)
                out.append({"value": sum(x["value"] for x in group) / len(group), "n": len(group),
                            "seq": max(ids)})
        return out

    def candidates(self) -> list[dict]:
        """Accepted values, best-supported first. Tiers, each from the live traces of 2026-12-17:
        1. two independent readings agree (scripted vs scripted or vs a good measure_feature): um-mems-pitch was
           solved this way (scripted 14.467 / 14.447 um, measure_feature 14.447 um).
        2. a scripted measure with all gates passed (um-lens-diameter, confidence 1.0, solved).
        3. two good measure_feature readings at one view that agree: um-mems-gap was solved on 1.5421 / 1.5416 um
           while its scripted values (16 nm, 6 nm at confidence 0.5, plausibility gate failed) were absurd.
        4. other scripted values, highest confidence first.
        A single good measure_feature reading is not accepted: good=true readings were wrong in
        um-lens-pillar-diameter (471/490/467 nm), um-asic-m3-width (198/285/425 nm) and um-tilt-height (47.5 um).
        Repetition only catches noise, not a method that is wrong every time (471/467 nm would pass it)."""
        tol, out = self.spec.tolerance, []
        for i, s in enumerate(self.stage_values):
            others = [o["value"] for j, o in enumerate(self.stage_values) if j != i] + [r["value"] for r in self.readings]
            tier = 1 if any(_agree(s["value"], v, tol) for v in others) else 2 if s["confidence"] >= CONFIDENT_STAGE else 4
            out.append({"value": s["value"], "tier": tier, "confidence": s["confidence"], "seq": s["seq"],
                        "source": f"run_stage('measure') confidence {s['confidence']:.2f}"})
        for g in self._repeats():
            tier = 1 if any(_agree(g["value"], s["value"], tol) for s in self.stage_values) else 3
            out.append({"value": g["value"], "tier": tier, "confidence": 0.0, "seq": g["seq"],
                        "source": f"{g['n']} agreeing measure_feature readings at one view"})
        return sorted(out, key=lambda c: (c["tier"], -c["confidence"], -c["seq"]))

    def best(self) -> list[float]:
        return [c["value"] for c in self.candidates()[:3]]

    def _advice(self) -> str | None:
        c = self.candidates()
        if c and c[0]["tier"] == 1:  # live um-lens-period: scripted 309.4 nm and a reading of 311.4 nm agreed at
            # 279 s, then it kept checking until the 180 actions ran out and nothing was submitted
            return "Two independent readings agree: call propose_submit(value=null) now."
        if c and c[0]["tier"] == 2:
            return "The scripted measure passed every quality gate: call propose_submit(value=null) now."
        return None

    def auto_propose(self) -> bool:
        """Propose the best accepted value without an LLM turn when the rules already say "propose now" (tier 1 or 2,
        the same cases as _advice). That turn only ever copied cands[0] (propose_submit(value=null)), and live it cost:
        um-lens-diameter 2 turns + get_state after its confidence-1.0 measure (98 s, solved); um-mems-pitch 3 turns,
        7 s after its two scripted values agreed (solved); um-lens-period ignored an agreement at 279 s and lost the
        submit to the action budget. The human approval and the submit confirmation still follow."""
        c = self.candidates()
        if self.proposal is not None or not c or c[0]["tier"] > 2:
            return False
        top, tol = c[0], self.spec.tolerance
        conf = max(x["confidence"] for x in c if _agree(x["value"], top["value"], tol))  # the agreeing stage's gates
        # Scored 2026-12-17: um-asic-m2-width went out at confidence 0.20 "agreeing with another reading" and was wrong;
        # the lowest auto-accepted reading that was right had 0.57 (um-pic-grating-duty). Below 0.5 Claude gets the turn.
        if conf < AUTO_PROPOSE_MIN_CONFIDENCE:
            return False
        self.proposal = {"value": float(top["value"]), "confidence": float(min(max(conf, 0.0), 1.0)),
                         "why": f"accepted without an LLM turn: {top['source']}"
                                + (" agrees with another reading" if top["tier"] == 1 else ", every gate passed"),
                         "source": top["source"]}
        trace.emit("agent", "auto_propose", params={"answer": {"value": self.proposal["value"]}, "tier": top["tier"]},
                   confidence=self.proposal["confidence"], why=self.proposal["why"])
        return True

    # ---- budget ---------------------------------------------------------------
    def refusal(self, key: str) -> str | None:
        """Why a heavy tool must not start now (it could spend the last actions or run past the deadline), or None."""
        need = config.TOOL_WRITES.get(key, 0)
        left = WRITE_BUDGET - self.inst.ledger.writes
        if need and left - need < MIN_WRITES_LEFT:  # live um-lens-period: refocus ran past the 180-action budget
            return f"{key} needs up to {need} actions but only {left} are left"
        secs, t = config.TOOL_SECONDS.get(key, 0), elapsed_s(self.inst)
        # The loop only checks the deadline before asking Claude; one refocus took 374 s (um-pic-cladding)
        if secs and t + secs > config.SUBMIT_DEADLINE_S:
            return f"{key} can take {secs} s but only {max(config.SUBMIT_DEADLINE_S - t, 0):.0f} s are left"
        return None

    def call(self, name: str, args: dict) -> list[dict] | str:
        fn = getattr(self, f"t_{name}", None)
        if fn is None or not isinstance(args, dict):
            raise ValueError(f"unknown tool or bad input: {name}")
        key = f"{name}/{args.get('name')}" if name == "run_stage" else name
        if why := self.refusal(key):
            raise ValueError(f"{why}: call propose_submit now")
        return fn(**args)

    # ---- tools ------------------------------------------------------------------
    def _srot_note(self, srot: float) -> str | None:
        # Live: in most runs Claude read srot ~85 deg after the scripted measure, took it for leftover
        # misalignment and zeroed it, then compared readings from a different view.
        if self.stage_view is not None and abs(srot) > 1e-3 and round(srot, 3) == self.stage_view[1]:
            return "srot was set on purpose by run_stage('measure') to make lines upright: leave it."
        return None

    def t_get_state(self) -> str:
        ro = self.inst.readouts()
        st = ro.get("stage") or {}
        ctl = self.inst.controls()
        out = {
            "mag": ro.get("mag"), "pixel_m": ro.get("pixel"), "focus_m": ro.get("focus"), "stage": st,
            "srot": ctl.get("srot"), "res": ctl.get("res"), "vacuum": ro.get("vacuum"), "beam": ro.get("beam"),
            "meters": parse_panel(ro), "time_used_s": round(elapsed_s(self.inst), 1),
            "writes_left": WRITE_BUDGET - self.inst.ledger.writes, "touch_alarms": self.inst.ledger.touch_alarms,
            "accepted_values": self.best(),
        }
        if note := self._srot_note(float(ctl.get("srot") or 0.0)):
            out["srot_note"] = note
        return json.dumps(out, default=str)

    def t_acquire_view(self) -> list[dict]:
        img, ro = self.inst.acquire()
        meta = {"mag": ro.get("mag"), "pixel_m": ro.get("pixel"), "note": "image is downscaled; 1024x768 original"}
        return [{"type": "text", "text": json.dumps(meta)},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64(img)}}]

    def t_set_controls(self, values: dict) -> str:
        bad = sorted(set(values) - SETTABLE)
        if bad:
            raise ValueError(f"not allowed: {bad}")
        out = self.inst.set(**values)
        if "srot" in values and self.stage_view is not None:
            out = {**out, "note": "srot changed: readings now are not re-checks of the run_stage('measure') value."}
        return json.dumps(out, default=str)

    def t_move_to(self, x: float, y: float) -> str:
        out = self.inst.move_to(float(x), float(y))
        srot = float(self.inst.controls().get("srot") or 0.0)
        if abs(srot) > 1e-6:
            out = {**out, "note": f"srot is {math.degrees(srot):.1f} deg: image directions are rotated, so offsets "
                                  "read off an image are not stage x, y."}
        return json.dumps(out, default=str)

    def t_ensure_imaging(self) -> str:
        align.ensure_imaging(self.inst)
        return "ok"

    def t_align_column(self) -> str:
        return json.dumps(align.align_column(self.inst))

    def t_autofocus(self) -> str:
        return json.dumps({"sharpness": align.autofocus(self.inst)})

    def t_refocus(self) -> str:
        if self.refocuses >= MAX_REFOCUS:
            raise ValueError(f"refocus already ran {MAX_REFOCUS} time(s) this run; another gives the same focus and "
                             f"costs 100-200 s. Measure, or propose_submit your best accepted value {self.best()}")
        self.refocuses += 1
        measure.refocus(self.inst)
        self.rejected_in_a_row = 0  # a sharper frame is a real reason to measure again
        c = self.inst.controls()
        return json.dumps({k: c.get(k) for k in ("focus", "stigX", "stigY", "mag")}, default=str)

    def t_find_candidates(self, k: int = 5) -> str:
        # Pixel -> stage positions are only right at srot 0 (imaging.geometry); find_candidates cannot see srot,
        # and after the scripted measure srot is often ~85 deg. So reset it here rather than return wrong positions.
        out: dict = {}
        srot = float(self.inst.controls().get("srot") or 0.0)
        if abs(srot) > 1e-6:
            self.inst.set(srot=0.0)
            out["note"] = (f"srot was {math.degrees(srot):.1f} deg; set to 0 so the stage positions are right. "
                           "This is a new view.")
        img, ro = self.inst.acquire()
        out["candidates"] = [c.to_dict() for c in locate.find_candidates(img, ro, self.spec, k=int(k))]
        return json.dumps(out)

    def t_run_stage(self, name: str) -> str:
        if name == "measure":
            if self.measure_stages >= MAX_MEASURE_STAGES:
                raise ValueError(f"run_stage('measure') already ran {MAX_MEASURE_STAGES} times: propose_submit your "
                                 f"best accepted value {self.best()}")
            self.measure_stages += 1
        res = {"align": align, "locate": locate, "measure": measure}[name].solve(self.inst, self.briefing)
        out = {"answer": res.answer, "confidence": res.confidence, "why": res.why}
        if name == "measure":
            v = res.answer.get("value")
            ok = isinstance(v, (int, float)) and math.isfinite(v)
            self.last_stage = {"value": float(v) if ok else None, "confidence": float(res.confidence),
                               "debug": dict(res.debug or {})}
            ctl = self.inst.controls()
            self.stage_view = _view_key(ctl)
            self.rejected_in_a_row = 0
            out["view"] = {"mag": ctl.get("mag"), "srot_deg": round(math.degrees(float(ctl.get("srot") or 0.0)), 1)}
            if note := self._srot_note(float(ctl.get("srot") or 0.0)):
                out["srot_note"] = note
            if ok:
                self.seq += 1
                self.stage_values.append({"value": float(v), "confidence": float(res.confidence),
                                          "view": self.stage_view, "seq": self.seq})
                if advice := self._advice():
                    out["advice"] = advice
        return json.dumps(out, default=str)

    def t_measure_feature(self) -> str:
        if self.rejected_in_a_row >= MAX_REJECTED_IN_A_ROW:
            raise ValueError(f"{MAX_REJECTED_IN_A_ROW} rejected readings in a row: stop re-measuring. propose_submit "
                             f"your best accepted value {self.best()}, or run_stage('measure') once")
        img, ro = self.inst.acquire()
        view = _view_key(self.inst.controls())
        m = measure.measure_feature(img, ro, self.spec, context=self.last_stage)
        det = m.details or {}
        good = bool(det.get("good")) and math.isfinite(m.value)  # `good` is the only flag; measure folds checks into it
        out = m.to_dict()
        if not good:
            # good=false values on live frames were streak widths (~4e-7 m on three challenges): never accept them
            self.rejected_in_a_row += 1
            out["accepted"] = False
            out["reject_reason"] = str(det.get("reject_reason") or det.get("dedicated_method_failed") or "good=false")
            out["note"] = "rejected: cannot be submitted."
            if self.rejected_in_a_row >= MAX_REJECTED_IN_A_ROW:
                out["note"] += (f" {MAX_REJECTED_IN_A_ROW} in a row: measure_feature is off now. propose_submit your "
                                f"best accepted value {self.best()} or run_stage('measure') once.")
            return json.dumps(out, default=str)
        self.rejected_in_a_row = 0
        tol = self.spec.tolerance
        same = [r["value"] for r in self.readings if r["view"] == view]
        self.seq += 1
        self.readings.append({"value": float(m.value), "view": view, "seq": self.seq})
        out["accepted"] = any(_agree(m.value, c["value"], tol) for c in self.candidates())
        if same and not any(_agree(m.value, v, tol) for v in same):
            out["note"] = (f"disagrees with {same} at this same view by more than {tol:.1%}: not repeatable. "
                           "Do not average; measure once more or propose another accepted value.")
        elif not out["accepted"]:
            out["note"] = (f"good, but one reading is not enough: measure again without changing any control; "
                           f"two readings must agree within {tol:.1%}.")
        if self.stage_view is not None and view != self.stage_view:
            out["view_note"] = "different view from run_stage('measure'): not a re-check of its value."
        if advice := self._advice():
            out["advice"] = advice
        return json.dumps(out, default=str)

    def t_ask_human(self, question: str) -> str:
        trace.emit("agent", "approval_request", params={"question": question}, why=question)
        t0 = time.monotonic()
        reply = self.ask(question) if self.ask else "No operator is available; decide yourself."
        trace.emit("human", "approval", params={"reply": reply, "wait_s": round(time.monotonic() - t0, 2)})
        return reply

    def t_propose_submit(self, value: float | None, confidence: float, why: str) -> str:
        cands = self.candidates()
        if not cands:
            raise ValueError("no accepted value yet: need a run_stage('measure') value, or two good=true measure_feature "
                             "readings at the same view that agree within the tolerance")
        if value is None:
            pick = cands[0]
        else:
            near = [c for c in cands if _agree(float(value), c["value"], self.spec.tolerance)]
            if not near:  # live um-lens-pillar-diameter: Claude submitted the mean of disagreeing readings
                raise ValueError(f"value {value} is not within {self.spec.tolerance:.1%} of an accepted value "
                                 f"{[c['value'] for c in cands]}")
            pick = min(near, key=lambda c: (c["tier"], abs(c["value"] - float(value))))
        self.proposal = {"value": float(pick["value"]), "confidence": float(min(max(confidence, 0.0), 1.0)),
                         "why": why, "source": pick["source"]}
        return "proposal recorded; the run ends now"


def _text(content: list[dict]) -> str:
    return " ".join(b.get("text", "") for b in content if b.get("type") == "text").strip()


def _exec(tools: Tools, name: str, args: dict, **extra) -> tuple[list[dict] | str, bool]:
    """Run one tool call; errors come back as text (is_error), never raised. Traced as agent.tool_call."""
    t0 = time.monotonic()
    try:
        out, err = tools.call(name, args), False
    except Exception as e:  # noqa: BLE001 - errors go back to Claude as is_error results
        out, err = f"Error: {type(e).__name__}: {e}", True
    trace.emit("agent", "tool_call", params={"tool": name, "input": args, "error": err,
                                             "tool_s": round(time.monotonic() - t0, 3), **extra},
               why=out[:200] if isinstance(out, str) else "image")
    return out, err


PRELUDE_STAGES = ("align", "locate", "measure")


def _prelude(inst: Instrument, tools: Tools) -> str:
    """The scripted stages and a get_state, before the first LLM call; returns their results for the task text.

    Every scored run of 2026-12-17 opened with exactly these calls, one per turn (64 turns, 47 s of LLM latency in
    16 runs, plus ensure_imaging, which align.solve already does). Same tools, same refusal rules and bookkeeping as
    when Claude asks for them; align and locate stop FINAL_STAGE_RESERVE_S before the deadline like the scripted run.
    """
    lines = []
    for name in PRELUDE_STAGES:
        cutoff = config.SUBMIT_DEADLINE_S - (0.0 if name == PRELUDE_STAGES[-1] else config.FINAL_STAGE_RESERVE_S)
        if elapsed_s(inst) > cutoff:
            lines.append(f"run_stage('{name}'): skipped, past the deadline")
            continue
        out, _ = _exec(tools, "run_stage", {"name": name}, prelude=True)
        lines.append(f"run_stage('{name}') -> {out}")
    out, _ = _exec(tools, "get_state", {}, prelude=True)
    lines.append(f"get_state -> {out}")
    return "\n".join(lines)


def run_agent(inst: Instrument, briefing: Briefing, dry_run: bool = True, confirm: Confirm | None = None,
              llm: LLM | None = None, ask: Callable[[str], str] | None = None,
              approve: Callable[[dict], bool] | None = None, prelude: bool | None = None) -> Result:
    """Claude-driven run. `approve(proposal)` is the human gate on the proposal (default: accept).

    prelude (default config.AGENT_PRELUDE): run align -> locate -> measure -> get_state before the first LLM call.
    Live submission still needs dry_run=False AND confirm() (same as the scripted pipeline).
    """
    if llm is None:
        from microscopy.orchestrator.llm import AnthropicLLM

        llm = AnthropicLLM()
    spec = challenges.spec_for(briefing)
    tools = Tools(inst, briefing, ask)
    system = [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]
    # Live um-asic-pad and um-tilt-height each spent a turn on ask_human only to read "No operator is available".
    tool_list = TOOLS if ask else [t for t in TOOLS if t["name"] != "ask_human"]
    task = (f"Challenge {briefing.id}. Task: {briefing.brief}\n\nParsed target: quantity={spec.quantity}, "
            f"feature={spec.feature}, unit={spec.unit}, tolerance={spec.tolerance:.1%}. {spec.hint}")
    stop_reason = "max_turns"
    if config.AGENT_PRELUDE if prelude is None else prelude:
        done = _prelude(inst, tools)
        task += ("\n\nAlready done before this conversation (the same tools; results as they returned; this "
                 f"run_stage('measure') counts towards the {MAX_MEASURE_STAGES} per run):\n{done}")
        if tools.auto_propose():
            stop_reason = "auto_propose"
    messages: list[dict] = [{"role": "user", "content": task}]
    tokens = {"input": 0, "output": 0, "cache_read": 0}
    warned = False
    for turn in range(config.LLM_MAX_TURNS):
        if tools.proposal is not None:
            break
        if elapsed_s(inst) > config.SUBMIT_DEADLINE_S - DEADLINE_MARGIN_S:
            stop_reason = "deadline"
            break
        writes_left = WRITE_BUDGET - inst.ledger.writes
        if writes_left < MIN_WRITES_LEFT:  # live run um-pic-grating-pitch lost its submit to the 180-action budget
            stop_reason = "write_budget"
            break
        turns_left = config.LLM_MAX_TURNS - turn
        if not warned and (turns_left <= WARN_TURNS_LEFT or writes_left <= WARN_WRITES_LEFT) and messages[-1]["role"] == "user":
            note = (f"Budget nearly spent: {turns_left} turns and {writes_left} actions left. Stop exploring. Call "
                    f"propose_submit now with your best accepted value {tools.best()}, or run_stage('measure') once if there is none.")
            if isinstance(messages[-1]["content"], list):
                messages[-1]["content"].append({"type": "text", "text": note})
            else:
                messages[-1]["content"] += "\n\n" + note
            trace.emit("agent", "budget_warning", params={"turns_left": turns_left, "writes_left": writes_left}, why=note)
            warned = True
        try:
            resp = llm.create(system=system, tools=tool_list, messages=messages)
        except Exception as e:  # noqa: BLE001 - API down must not lose the run: fall back
            trace.emit("agent", "llm_error", params={"error": f"{type(e).__name__}: {e}"}, why="LLM call failed")
            stop_reason = "llm_error"
            break
        usage = resp.get("usage", {})
        tokens["input"] += usage.get("input_tokens", 0)
        tokens["output"] += usage.get("output_tokens", 0)
        tokens["cache_read"] += usage.get("cache_read_input_tokens", 0)
        content = resp.get("content", [])
        # t_run_s: the scored clock (server time_used when known) at the reply, so the next live traces split LLM
        # time from tool time on the clock that counts; the 2026-12-17 traces only had wall time.
        trace.emit("agent", "llm_call", params={"turn": turn, "stop_reason": resp.get("stop_reason"),
                                                "latency_s": resp.get("_latency_s"), "usage": usage,
                                                "t_run_s": round(elapsed_s(inst), 2), "writes": inst.ledger.writes},
                   why=_text(content)[:300])
        if resp.get("stop_reason") == "refusal":
            stop_reason = "refusal"
            break
        messages.append({"role": "assistant", "content": content})  # full content, thinking blocks unchanged
        uses = [b for b in content if b.get("type") == "tool_use"]
        if not uses:
            if tools.proposal is None and turn < config.LLM_MAX_TURNS - 1:
                messages.append({"role": "user", "content": "Call propose_submit now (value null = best accepted value)."})
                continue
            stop_reason = "end_turn"
            break
        results = []
        for b in uses:
            out, err = _exec(tools, b["name"], b.get("input") or {})
            results.append({"type": "tool_result", "tool_use_id": b["id"], "content": out, "is_error": err})
        messages.append({"role": "user", "content": results})  # all results in ONE user message
        if tools.proposal is not None:
            stop_reason = "proposed"
            break
        if tools.auto_propose():
            stop_reason = "auto_propose"
            break

    cands = tools.candidates()
    lone = tools.readings[-1]["value"] if tools.readings else None  # good=true but never repeated
    if tools.proposal is None and cands:  # fallback 1: best-supported accepted value (Tools.candidates), no extra time
        why = f"agent stopped ({stop_reason}) without a proposal: best supported value, {cands[0]['source']}"
        trace.emit("agent", "fallback", why=why)
        final = Result({"value": cands[0]["value"]}, 0.0, why, debug={"fallback": True})
    elif tools.proposal is None:  # fallback 2: always end with an answer
        why = f"agent stopped ({stop_reason}) without a proposal: scripted measure fallback"
        trace.emit("agent", "fallback", why=why)
        if WRITE_BUDGET - inst.ledger.writes < MIN_WRITES_LEFT:  # no room for the solver: keep the submit
            res = Result({}, 0.0, "no actions left for the scripted measure")
        elif lone is not None and tools.refusal("run_stage/measure"):  # it could cost the submit; we have a reading
            res = Result({}, 0.0, "no room for the scripted measure")
        else:
            try:
                res = measure.solve(inst, briefing)
            except Exception as e:  # noqa: BLE001 - a broken stage must not lose the run
                res = Result({}, 0.0, f"measure raised {type(e).__name__}: {e}")
        if not valid_answer(briefing.kind, res.answer) and lone is not None:
            # a lone good=true reading is weak (um-tilt-height's was wrong) but beats the fixed placeholder
            res = Result({"value": lone}, 0.0, f"{res.why}; last good=true reading, not repeated")
        if not valid_answer(briefing.kind, res.answer):
            res = fallback_result(briefing, res)
        final = Result(res.answer, 0.0, f"{why}; {res.why}", debug={"fallback": True})
    else:
        p = tools.proposal
        trace.emit("agent", "approval_request", params={"answer": {"value": p["value"]}}, confidence=p["confidence"],
                   why=p["why"])
        t0 = time.monotonic()
        ok = approve(p) if approve else True
        trace.emit("human", "approval", params={"approved": ok, "wait_s": round(time.monotonic() - t0, 2)})
        if not ok:  # rejected: keep the measurement but record that a human vetoed the agent's reasoning
            p = {**p, "why": f"human rejected agent proposal; kept value. {p['why']}", "confidence": 0.0}
        final = Result({"value": p["value"]}, p["confidence"], p["why"], debug={"fallback": False, "source": p["source"]})
    final.debug.update(agent_stop=stop_reason, tokens=tokens, turns=len([m for m in messages if m["role"] == "assistant"]))
    trace.emit("agent", "result", params={"answer": final.answer, "stop": stop_reason, "tokens": tokens},
               confidence=final.confidence, why=final.why)
    return finalize(inst, briefing, final, dry_run, confirm)
