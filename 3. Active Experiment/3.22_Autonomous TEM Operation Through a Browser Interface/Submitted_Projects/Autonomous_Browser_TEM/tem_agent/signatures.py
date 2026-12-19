"""DSPy signatures for the vision-only TEM operator."""

from __future__ import annotations

from typing import Literal, Optional

import dspy
from pydantic import BaseModel, Field

ActionKind = Literal[
    "click", "double_click", "right_click", "drag", "scroll", "move", "key", "type", "wait",
    "zoom", "step_done", "step_failed", "ask_user",
]


class Action(BaseModel):
    """One UI action. Coordinates are viewport pixels read from the screenshot rulers."""

    kind: ActionKind = Field(description=(
        "click/double_click/right_click at (x,y) [repeat = number of clicks]; "
        "drag from (x,y) to (x2,y2); scroll = hover (x,y) and turn the wheel `notches` "
        "(positive = down); move = hover (x,y); key = press `key` [repeat]; type = type `text`; "
        "wait = pause `seconds`; zoom = get a magnified view of the box (x,y)-(x2,y2) of the current "
        "screenshot before acting (no UI change); step_done = the step's success criteria are visibly met "
        "(optionally give the evidence box (x,y)-(x2,y2) for the verifier); step_failed = give up on the step; ask_user = ask the human supervisor for permission to break a protocol "
        "constraint (put the exact constraint in `constraint` and the question + why it is needed in `text`; "
        "nothing is clicked, you get the answer next turn)."))
    x: Optional[int] = None
    y: Optional[int] = None
    x2: Optional[int] = None
    y2: Optional[int] = None
    repeat: int = Field(default=1, description="clicks/key presses to send (1-50)")
    notches: Optional[int] = None
    key: Optional[str] = Field(default=None, description="Playwright key name: F7, F8, Escape, Enter, f ...")
    text: Optional[str] = None
    constraint: Optional[str] = Field(default=None, description="ask_user only: the constraint you need to break")
    seconds: Optional[float] = None
    target: str = Field(default="", description="what UI element the action is aimed at")
    expect: str = Field(default="", description="what should visibly change if the action works")


class OperateStep(dspy.Signature):
    """You are an expert TEM operator controlling a digital-twin transmission electron microscope ONLY through
    what you can see on screen and through mouse/keyboard actions. You cannot read program state any other way.

    Each turn you receive the current screenshot (with pixel rulers on the top and left edges) and optionally a
    zoomed view you asked for. Look carefully, compare with what the previous action was expected to do, then choose
    exactly ONE next action that makes progress on the current protocol step.

    Rules:
    - Aim at the centre of small buttons; read coordinates from the rulers (zoom first if a target is tiny or you
      are unsure; a zoomed view carries its own rulers in full-screen coordinates).
    - After an action, verify its effect on the next screenshot before repeating it. If nothing changed, re-aim.
    - Learn a control's step size from one press, then use `repeat` for the remaining presses.
    - Report every instrument value you can read in `readouts` (name -> value with unit).
    - Choose step_done only when the step's success criteria are visibly satisfied on THIS screenshot.
    - Stay within the protocol constraints. If the step truly cannot be completed without breaking one, do NOT
      break it on your own and do not give up silently: use ask_user, quoting the constraint and explaining why.
      If the supervisor allows it, the constraint is listed as WAIVED and you may proceed; if not, find another
      way within the constraints or use step_failed."""

    protocol: str = dspy.InputField(desc="protocol overview, objective and constraints")
    ui_guide: str = dspy.InputField(desc="operator manual for this instrument UI")
    current_step: str = dspy.InputField(desc="the step to accomplish now")
    success_criteria: str = dspy.InputField()
    history: str = dspy.InputField(desc="previous actions in this step and their outcomes, oldest first")
    feedback: str = dspy.InputField(desc="notes from the independent verifier or the harness; empty if none")
    screenshot: dspy.Image = dspy.InputField(desc="current screen, viewport pixels")
    zoom_view: Optional[dspy.Image] = dspy.InputField(desc="magnified crop you requested last turn, or None")
    zoom_box: str = dspy.InputField(desc="viewport box of the zoom view, or 'none'")

    observation: str = dspy.OutputField(desc="what is on screen now that matters for this step; did the last action work?")
    reasoning: str = dspy.OutputField(desc="think step by step: compare the screen with what the previous action was "
                                           "expected to do, check the success criteria, and decide the best next action")
    readouts: dict[str, str] = dspy.OutputField(desc="instrument values legible right now, e.g. {'Defocus': '-60 nm'}")
    plan: str = dspy.OutputField(desc="short plan for the rest of this step")
    action: Action = dspy.OutputField()


class VerifyStep(dspy.Signature):
    """You are an independent, skeptical QA inspector for a TEM operating protocol. Judge ONLY from the
    screenshot(s): do the visible instrument indicators satisfy the step's success criteria right now?
    Quote the exact on-screen text/values you rely on. If something required is not visible or not legible,
    the step is NOT verified. Judge only the success criteria: values the operator had to report are checked
    separately by the harness, so do not reject a step for missing notes or descriptions."""

    step: str = dspy.InputField()
    success_criteria: str = dspy.InputField()
    operator_claim: str = dspy.InputField(desc="what the operator believes was achieved")
    screenshot: dspy.Image = dspy.InputField()
    evidence_view: Optional[dspy.Image] = dspy.InputField(desc="magnified view of the evidence region, or None")

    readouts: dict[str, str] = dspy.OutputField(desc="values read on screen relevant to the criteria")
    evidence: str = dspy.OutputField(desc="quoted on-screen text supporting the verdict")
    verified: bool = dspy.OutputField()
    issue: str = dspy.OutputField(desc="if not verified: what is missing or wrong and what to do; else empty")


class WriteReport(dspy.Signature):
    """Write a concise, factual run report for a TEM operating protocol executed by an autonomous agent on a
    digital-twin microscope. Use only the supplied step records. Markdown, with: Summary (pass/fail, key final
    settings), Step-by-step results (what was done, verified values, issues), Instrument state & safety
    (dose, filament wear, CCD, vacuum if known), Observations and recommendations."""

    protocol: str = dspy.InputField()
    step_records: str = dspy.InputField(desc="JSON list of per-step outcomes, actions and verifier evidence")
    report_markdown: str = dspy.OutputField()


class PlannedStep(BaseModel):
    """One protocol step written by the planner (same fields as a YAML protocol step)."""

    id: str = Field(description="short snake_case id, unique within the plan")
    title: str
    instruction: str = Field(description="what the operator must do, naming the exact UI controls from the UI guide")
    success: str = Field(description="what must be VISIBLE on screen when the step is done (readout values, labels)")
    max_actions: int = Field(default=12, description="action budget, 4-30")
    hold_s: float = Field(default=0.0, description="seconds to wait before verification (settling / held goals)")
    critical: bool = Field(default=False, description="abort the rest of the plan if this step fails")
    verify: bool = Field(default=True, description="false only for purely informational steps (e.g. 'describe ...')")
    record: list[str] = Field(default_factory=list,
                              description="readout names the operator must report in `readouts` during the step "
                                          "(e.g. ['Magnification', 'Defocus']); checked by the harness, not on screen")


class ConstraintWaiver(BaseModel):
    constraint: str = Field(description="the exact constraint text that the plan needs to break")
    reason: str = Field(description="why the task cannot be done without breaking it, and what will be done")


class PlanTask(dspy.Signature):
    """You are the planning lead for an autonomous, vision-only TEM operator working on a digital-twin
    transmission electron microscope. A user has given a task in natural language. Write a complete OPERATING
    PROTOCOL for it, of the same kind and level of detail as the example protocols: a name, an objective, the
    task-specific constraints, and ordered steps. The operator executes it ONLY by looking at screenshots and using
    the mouse and keyboard; an independent verifier checks every step from a screenshot.

    Freedom of means: you are NOT limited to particular tools. Use ANY control, window, panel, mode, key, button,
    aperture, detector or readout the instrument UI offers, whether or not the UI guide or the example protocols
    mention it. The examples show the format only; the UI guide is a manual, not a whitelist. Choose whatever best
    accomplishes the user's goal. (Only the safety constraints below still need the supervisor's permission.)

    Observe before planning: if you do not yet know which controls the instrument offers for this task (for
    example, a mode, aperture or readout not described in the UI guide, or not visible on the current screenshot),
    do not guess. Fill `survey_request` and leave `steps` empty: the operator will then explore the UI WITHOUT
    changing any setting (open windows, expand panels, scroll the knob rows, hover, zoom) and report every control
    and readout it finds. You get the findings in `instrument_survey` and plan again. Request a survey only when it
    adds information that `instrument_survey` does not already contain; leave `survey_request` empty when you
    can plan now.

    How to write the protocol:
    - Start from the state the instrument is in NOW (current screenshot, session history): skip set-up that is
      already done, but include a set-up step if the windows/readouts the later steps rely on are not visible.
    - Typical structure: bring up the needed UI and readouts -> record the starting state -> one step per goal
      (one control or one target per step) -> a final verification step (e.g. read the values back, Session report)
      when the task allows it.
    - In each `instruction` name the exact controls from the UI guide (e.g. FOCUS [F] "-" in the F7 Control panel),
      the direction and a sensible increment strategy ("press once to learn the step size, then ..."), and what to
      read back. No pixel coordinates.
    - Each `success` must be observable on screen: readout names with target values and an acceptable window,
      labels, indicators or tracker messages. Never require hidden program state.
    - ONE screenshot must be able to show the whole `success`. Windows have states that exclude each other (for
      example, the "Instrument controls" readouts are visible only when expanded, the live camera image only when
      collapsed). Never combine things from different states in one criterion: split them into two steps, or put the
      values in `record` and keep `success` to the state the step ends in.
    - Values the operator must READ AND REPORT (starting readouts, camera length, peak dose, ...) go in `record`,
      not in `success`. The harness checks that the operator reported them in `readouts` during the step. The
      verifier only judges `success` on the final screenshot and never sees the operator's notes, so `success` must
      not mention "the operator's recorded readouts / description".
    - Do not assume the twin produces a phenomenon you have not seen in it (e.g. diffraction rings for this
      specimen). Where that is uncertain, put the observable mode change in `success` (LED lit, mode readout), and
      the description of what appears in `record`.
    - Set hold_s for goals that must be held (the twin checks some goals over time), max_actions realistic (6-20),
      critical=true for steps later steps depend on, verify=false only for purely descriptive steps.
    - `task_constraints`: extra constraints specific to this task (what must not be touched or changed), in the
      style of the examples. The instrument constraints apply anyway; do not repeat them.
    - Instrument constraints may only be broken with the human supervisor's permission. If the task cannot be done
      without breaking one, still write the protocol, and list every such constraint in `constraint_waivers` with
      the reason: the supervisor will be asked before anything runs. Never plan to break a constraint without
      listing it. Leave `constraint_waivers` empty when the plan respects all constraints.
    - REFINEMENT: if `previous_attempts` is not empty, earlier protocols for THIS task failed. Diagnose the root
      cause of each failure from the step outcomes, verifier issues and last actions (wrong control or direction,
      control hidden or not scrolled into view, increment too small, action budget too small, a success criterion
      that is not visible or too strict, a window covering the readout, a goal not held long enough, ...).
      Write an IMPROVED protocol that continues from the CURRENT state: skip what is already achieved and visible,
      and fix the instructions, success criteria, hold times or budgets of what failed. Do not repeat a protocol
      that failed unchanged, and never weaken the user's actual goal just to make verification pass. Say in
      `reply` what you changed and why.
    - If the task is impossible through this UI or too ambiguous to act on, return an EMPTY step list and ask or
      explain in `reply`.
    - `reply` is shown to the user: one or two sentences summarizing the protocol, or your question."""

    request: str = dspy.InputField(desc="the user's task")
    ui_guide: str = dspy.InputField(desc="operator manual for this instrument UI")
    constraints: str = dspy.InputField(desc="instrument safety constraints (and any already waived by the supervisor)")
    example_protocols: str = dspy.InputField(desc="protocols written earlier for other tasks: follow their format "
                                                  "and level of detail, not their content")
    session_history: str = dspy.InputField(desc="earlier tasks in this session, their outcomes and last readouts")
    previous_attempts: str = dspy.InputField(desc="failed earlier attempts at THIS task (protocol, step outcomes, "
                                                  "verifier issues, last actions), or '(first attempt)'")
    instrument_survey: str = dspy.InputField(desc="what earlier read-only surveys of the instrument UI found "
                                                  "(windows, controls, modes, readouts), or '(no survey yet)'")
    screenshot: dspy.Image = dspy.InputField(desc="the current screen")

    reply: str = dspy.OutputField(desc="message to the user: protocol summary (or what was changed in a "
                                       "refinement round), or the question / refusal reason")
    name: str = dspy.OutputField(desc="protocol title, e.g. 'Raise magnification to 800 kx and refocus'")
    objective: str = dspy.OutputField(desc="what the protocol achieves and how it is verified; empty if no plan")
    task_constraints: list[str] = dspy.OutputField(desc="task-specific constraints (may be empty)")
    constraint_waivers: list[ConstraintWaiver] = dspy.OutputField(
        desc="instrument constraints this protocol needs to break, each needing the supervisor's permission; "
             "usually empty")
    steps: list[PlannedStep] = dspy.OutputField(desc="the protocol steps; empty list if no plan or if you request "
                                                     "a survey first")
    survey_request: str = dspy.OutputField(desc="what the operator should look for in a read-only survey before "
                                                "you plan (which windows to open, which panels to scroll, which "
                                                "controls/modes/readouts to find); empty if you can plan now")
