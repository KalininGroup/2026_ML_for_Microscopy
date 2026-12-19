"""Agent loop v2 for B2 and B3 (harness v3): one main agent per track, sub-agents as its tools. v1 (loop.py) is
the fixed pipeline.

Before try 1 the researcher runs once alone (the research phase, its own 12 literature calls) and writes a brief.
The main ReAct agent keeps one session for the whole track and decides its own order. It reaches the literature
only through the researcher (ask_researcher), runs experiments (run_experiment: code checks, then the critic),
and asks the analyst what the errors of a run show (analyse_run; the analyst sees the error maps of the worst
fields as images, with per-field facts). Each sub-agent is a fresh, short agent with
its own call limit and its own model from the Router (B2: one model for every role; B3: one per role), so B2
and B3 differ only in the model per role.
A per-track memory file (memory.py) holds the literature notes, analyses and decisions. It goes into every
prompt and survives a crash. Context editing clears old tool output (paper text) from the main session once it
grows past 60k tokens; the notes stay in memory. Every run reports its epochs and training curve, and before a
run code states the epochs the 8 minutes allow (the platform's speed table next to its B0 summary). On-demand skills (skills/manifest.json) are pushed by code
with the run result when their trigger holds.
Code enforces only the hard limits (requirements R4, R8, R9 and the team decisions):
  - at most TRIES training runs (a crash or a timeout counts),
  - at most 4 literature calls between two runs (Nick's session), spent by the researcher,
  - only settings from the menu, never the test split,
  - the same critic check before every run in both tracks (a "revise" costs no run, once per run).
Code gives the keep decision, the verdict on the prediction and the logbook row; the LLMs only decide.
A failed sub-agent (model error, no answer, call limit) is recorded and the track goes on.
Resumes from the logbook and the memory file, so a crash never repeats or loses a run. Same constructor as v1.
"""

import json
import os
import threading
import time
from typing import Literal

from langchain.agents.middleware import ClearToolUsesEdit, ContextEditingMiddleware
from pydantic import BaseModel, Field

from mh3._deps import append_row, read_rows
from mh3.agent.card import (Analysis, CardReview, CardSet, Findings, card_config, card_rule_problems,
                            keep_rule_line, review_problems, verdict)
from mh3.agent.loop import (B0_SUMMARY, BRIEFING, REPO, SKILLS, TRIES, _read, b0_device, b0_mean, best_kept,
                            error_pattern, noise_band)
from mh3.agent.memory import QUOTES_ARE_DATA, TrackMemory
from mh3.agent.models import LADDER, Router, UsageMeter, make_model
from mh3.agent.skills_wiring import check_skills, due_skills, load_manifest
from mh3.agent.training_facts import expected_epochs, load_speed_table, training_curve
from mh3.config import B0_CONFIG, keep_change

MAIN_CALLS = 80  # cost guard for one track (about 20 model turns per run), not a research limit
SUB_CALLS = {"researcher": 10, "analyst": 4, "critic": 3}  # model calls per sub-agent call
RESEARCH_PHASE_CALLS = 12  # literature calls of the research phase before try 1, same in B2 and B3 (team, 18 Dec)
RESEARCH_PHASE_MODEL_CALLS = RESEARCH_PHASE_CALLS + 4  # every literature call, submit_findings, the last reply
PHASE_QUESTION = (
    "What limits the accuracy of phase segmentation in SEM images of ferrite and martensite, what is known about "
    "each kind of setting in the menu (architecture, encoder, loss, class weight, augmentation, crop, learning rate, "
    "post-processing) when training time is fixed, and which papers test such settings on micrographs? Ask method "
    "questions without material words and error questions with them.")
# the main session only: old tool output (paper text, findings) is cleared past 60k tokens; the notes stay in memory
MAIN_MIDDLEWARE = [ContextEditingMiddleware(edits=[ClearToolUsesEdit(
    trigger=60000, keep=3, clear_tool_inputs=False, exclude_tools=["run_experiment", "show_state"],
    placeholder="Cleared to save space. show_state has the notes of this track.")])]
# the last message of an agent run that the call limit or the retry middleware ended
LIMIT_TEXT, ERROR_TEXT = "Model call limits exceeded", "Model call failed after"
SPEED_TABLE = "speed_table.json"  # scripts/speed_table.py, in the platform's folder next to its B0 summary

KINDS = {"method": "This is a method question: it asks how a training setting or method behaves in general.",
         "error": "This is an error question: it starts from an error seen in a run.",
         "phase": "This is the research phase before the first run. Its notes go to every later prompt of this track."}


def _printable(content):
    """A message for the trace: text as is, an image block as a short placeholder."""
    if isinstance(content, str):
        return content
    return "\n\n".join(f"[image {str(b.get('mime_type', '')).split('/')[-1]}, {len(b.get('data', '')) * 3 // 4} bytes]"
                        if b.get("type") == "image" else str(b.get("text", "")) for b in content)


class ResearchQuestion(BaseModel):
    question: str = Field(description="one question for the literature")
    kind: Literal["method", "error"] = Field(
        description="method: how a setting or method behaves in general, without material words; "
                    "error: starts from an error seen in a run")


class RunNumber(BaseModel):
    run: int = Field(description="the number of a finished run")


class AgentLoopV2:
    """run_track() runs one track to its end. Everything external is injectable for tests."""

    def __init__(self, track, lit=None, runner=None, model_factory=make_model, tries=TRIES,
                 b2_model=None, results_dir=None, summary_path=B0_SUMMARY, skills_dir=SKILLS, log=print,
                 tracer=None, role_models=None, cooldown_s=0, max_gpu_c=None):
        assert track in ("B2", "B3"), "the agent runs the agent tracks B2 and B3"
        if runner is None:
            from mh3.runner import run_experiment as runner
        self.track, self.lit, self.runner, self.tries = track, lit, runner, tries
        self.model_factory, self.results_dir, self.log = model_factory, results_dir, log
        self.meter = UsageMeter()
        self.router = Router(track, role_models=role_models, meter=self.meter,
                             **({"b2_model": b2_model} if b2_model else {}))
        self.tracer = tracer
        self.emit = tracer.emit if tracer else (lambda *a, **k: None)
        self.noise, self.b0 = noise_band(summary_path), b0_mean(summary_path)
        self.summary_path = summary_path
        self.speed_table = self._load_speed_table(summary_path)
        self.system = _read(BRIEFING)
        self.skills_dir = skills_dir
        self.manifest = load_manifest(skills_dir)  # which skill goes to which role (skills/manifest.json)
        if problems := check_skills(self.manifest, skills_dir):
            raise RuntimeError("skill wiring is broken, fix skills/manifest.json:\n- " + "\n- ".join(problems))
        self.skills_used, self.skills_missing = set(), set()  # missing: in the manifest but not loaded
        self.cooldown_s, self._last_run_end = cooldown_s, 0.0  # pause between runs, so the GPU/CPU cools down
        self.max_gpu_c = max_gpu_c  # None: no heat guard (tests); scripts set it, default 68 C
        # built here, not in run_track: scripts/agent_tools.py drives _run without run_track
        self.memory = TrackMemory.for_track(results_dir, track)
        self.rows, self.analyses = [], []  # analyses since the last logbook row; the next row (or the track end) carries them

    def _skill_text(self, role, name):
        path = os.path.join(self.skills_dir, f"{name}.md")
        if not os.path.exists(path):
            self.skills_missing.add(name)
            self.emit("skill_missing", role=role, skill=name)
            return None
        text = _read(path)
        self.skills_used.add(name)
        self.emit("skill", role=role, skill=name, chars=len(text))
        return text

    def _skills(self, role):
        names = list(self.manifest["always"][role])
        if role == "main" and self.track == "B3":
            names += self.manifest.get("b3_only", [])  # B3 only: the main agent also gets model-choice
        return [t for t in (self._skill_text(role, n) for n in names) if t]

    def _due_skill_text(self):
        """The text of every on-demand skill whose trigger holds now, for the main agent."""
        names = due_skills(self.rows, self.tries, self.manifest)
        texts = [t for t in (self._skill_text("main", n) for n in names) if t]
        return "\n\nSkills for this moment, pushed by code:\n\n" + "\n\n".join(texts) if texts else ""

    def _agent(self, role, tools, content, calls, step, middleware=None):
        """One agent run. step names the purpose of the call (propose, research, analyse, critic) for the cost
        per step. content is the user message: text, or content blocks."""
        from langchain.agents import create_agent
        from langchain.agents.middleware import ModelCallLimitMiddleware, ModelRetryMiddleware

        name = self.router.pick(role)
        self.emit("agent_start", role=role, step=step, model=name, why=self.router.log[-1]["why"],
                  tools=[t.name for t in tools])
        agent = create_agent(self.model_factory(name, role, self.meter), tools,
                             system_prompt="\n\n".join([self.system, *self._skills(role)]),
                             middleware=[ModelCallLimitMiddleware(run_limit=calls, exit_behavior="end"),
                                         ModelRetryMiddleware(max_retries=2), *(middleware or [])])
        self.emit("prompt", role=role, step=step, text=_printable(content))  # never base64 image data in the trace
        cfg = {"recursion_limit": 4 * calls + 10, "metadata": {"mh3_role": role, "mh3_step": step}}
        if self.tracer:
            cfg["callbacks"] = [self.tracer]
        n0 = len(self.meter.calls)
        result = agent.invoke({"messages": [{"role": "user", "content": content}]}, cfg)
        if role != "main":  # the model calls this sub-agent run used of its limit, for router.stats()
            used = sum(1 for r in self.meter.calls[n0:] if r.get("role") == role and "error" not in r)
            self.router.note(role, name, calls_used=used, limit=calls)
        msgs = result.get("messages", [])
        text = msgs[-1].text if msgs and hasattr(msgs[-1], "text") else ""
        self.emit("agent_end", role=role, step=step, text=text)
        return text

    # ------------------------------------------------------------------ sub-agents

    def _sub_run(self, role, step, tools, content, calls=None):
        """Run one sub-agent. Returns (text, error); error is None unless the run broke or hit its limit."""
        calls = calls or SUB_CALLS[role]
        try:
            text = self._agent(role, tools, content, calls, step)
        except Exception as e:  # a model or tool error the middleware did not absorb; KeyboardInterrupt still stops
            return "", f"{type(e).__name__}: {e}"[:300]
        if text.startswith(LIMIT_TEXT):
            return text, f"it reached its limit of {calls} model calls"
        if text.startswith(ERROR_TEXT):
            return text, text[:300]
        return text, None

    def _sub_failed(self, role, reason):
        self.router.failed(role)
        self.emit("agent_failed", role=role, reason=reason)
        return f"{role} failed: {reason}. No answer was stored. You can call the tool again or go on without it."

    @staticmethod
    def _submit_tool(name, schema, holder, description):
        from langchain_core.tools import StructuredTool

        def submit(**kw):
            holder["obj"] = schema(**kw)
            return "Recorded. Reply with one short line."
        return StructuredTool.from_function(submit, name=name, args_schema=schema, description=description)

    def _research_tools(self, counts, try_number):
        """The session's literature tools, wrapped so every call is written to memory as it happens."""
        from langchain_core.tools import StructuredTool
        from mh3.literature import langchain_tools

        def wrap(base):
            def call(**kw):
                try:
                    text, row = base.func(**kw)
                except Exception as e:
                    self._note_literature(base.name, kw, {"status": "error", "error": f"{type(e).__name__}: {e}"},
                                          counts, try_number)
                    raise
                self._note_literature(base.name, kw, row or {}, counts, try_number)
                return text, row
            return StructuredTool.from_function(call, name=base.name, description=base.description,
                                                args_schema=base.args_schema, response_format="content_and_artifact",
                                                handle_tool_error=True)
        return [wrap(t) for t in langchain_tools(self.lit)]

    def _note_literature(self, tool, args, row, counts, try_number):
        status = row.get("status") or "ok"
        if status in ("refused", "off"):
            return  # no call was made (limit reached, or literature off)
        if tool == "search_papers":
            data = {"tool": tool, "query": args.get("query", ""), "why": args.get("why", "")}
        else:
            paper = row.get("paper") if isinstance(row.get("paper"), dict) else {}
            data = {"tool": tool, "paper": paper.get("id") or args.get("paper_id", ""),
                    "question": args.get("question", ""), "section": args.get("section")}
        if status != "ok":
            data["error"] = str(row.get("error") or status)
            counts["failed"] += 1
        self.memory.add("literature", try_number, data)

    def _researcher_prompt(self, question, kind):
        return "\n\n".join([
            self.memory.text(),
            f"{'Question for the research phase' if kind == 'phase' else 'Question from the main agent'}: {question}\n"
            f"{KINDS[kind]}",
            f"Literature calls left: {self.lit.calls_left()}. Each search or read uses one. Do not send a search "
            "listed above again. Read a paper listed above again only with a new question.",
            "When you are done, call submit_findings once. Give each claim with its passage id and a quote copied "
            "word for word from that passage. Code checks every quote and drops a quote it cannot find in its "
            "passage. List what stays open."])

    def _research(self, question, kind, step="research", calls=None, try_number=None):
        """Run the researcher once. Returns (text for the main agent, findings or None).
        findings = {"claims": [{"passage", "quote", "claim"}], "open": [str], "failed_calls": int}, with only
        the quotes that passed the session's check. Searches, reads and accepted quotes go to memory."""
        t = len(self.rows) + 1 if try_number is None else try_number
        holder, counts = {}, {"failed": 0}
        tools = [*self._research_tools(counts, t),
                 self._submit_tool("submit_findings", Findings, holder,
                                   "Hand back your findings. Each claim needs the passage id and a quote copied word "
                                   "for word from that passage. Code checks every quote.")]
        text, error = self._sub_run("researcher", step, tools, self._researcher_prompt(question, kind), calls)
        left = f"Literature calls left: {self.lit.calls_left()}."
        if "obj" not in holder:  # none of its text goes to the main agent: only checked findings do
            reason = error or ("it gave no findings" if text.strip() else "it ended without findings and without text")
            return self._sub_failed("researcher", reason) + " " + left, None
        self.router.succeeded("researcher")
        kept, dropped = [], []
        for c in holder["obj"].claims:
            ev = self.lit.check_evidence([{"passage": c.passage, "quote": c.quote, "supports": f"{kind} question",
                                           "expect": c.claim}], record=False)  # not a card's citation: not counted
            if ev.ok:
                kept.append(c.model_dump())
                self.memory.add("literature", t, {"tool": "quote", **c.model_dump()})
            else:
                dropped.append(f"{c.passage}: the quote was not found in that passage")  # never the paper's text
        findings = {"claims": kept, "open": list(holder["obj"].open), "failed_calls": counts["failed"]}
        self.emit("findings", findings=findings, dropped=dropped)
        lines = ["Researcher findings. Each quote below passed the check against its passage.", QUOTES_ARE_DATA]
        lines += [f"- {c['passage']}: {c['claim']} Quote: {json.dumps(c['quote'], ensure_ascii=False)}" for c in kept]
        if not kept:
            lines.append("- No claim with a quote that passed the check.")
        if findings["open"]:
            lines += ["Open questions:", *(f"- {q}" for q in findings["open"])]
        if dropped:
            lines += ["Dropped quotes (not stored):", *(f"- {d}" for d in dropped)]
        if counts["failed"]:
            lines.append(f"Literature calls that failed: {counts['failed']}.")
        lines.append(left)
        return "\n".join(lines), findings

    @staticmethod
    def _fields_text(row):
        """Every validation field of a run, worst first (what inspect_errors shows), or None."""
        per = (row or {}).get("per_image")
        if not per:
            return None
        per = sorted(per, key=lambda p: p["iou_martensite"])
        return "field  iou_martensite  true_frac  pred_frac\n" + "\n".join(
            f"{p['id']:>5}  {p['iou_martensite']:.3f}  {p['frac_gt']:.3f}  {p['frac_pred']:.3f}" for p in per)

    def _analyst_content(self, row):
        """The analyst's message for one run: a text block (state with the notes, the run's numbers, the task), then
        the per-field facts and the error maps of the worst fields from field_facts.analyst_content. A failed run or
        a run without maps gets text only, and the text says the maps are missing (Review Focus 4)."""
        from mh3.agent.field_facts import analyst_content, b0_run_dir, field_facts, load_val_images
        facts = {k: row.get(k) for k in ("try", "change", "hypothesis", "status", "val", "decision",
                                         "decision_reason", "verdict", "errors", "epochs", "expected_epochs", "curve")}
        per = row.get("per_image") or []
        data_root = os.environ.get("MH3_DATA", os.path.join(REPO, "data"))  # the same fallback as the runner
        run_dir = row.get("run_dir") or (os.path.join(self._results_root(), "runs", row["run_id"])
                                         if row.get("run_id") else None)
        blocks = analyst_content(run_dir if run_dir and os.path.isdir(run_dir) else None,
                                 b0_run_dir(self.summary_path, self._results_root()),
                                 field_facts(load_val_images([p["id"] for p in per], data_root=data_root)
                                             if per else {}, per))
        maps = any(b.get("type") == "image" for b in blocks)
        head = "\n\n".join([
            self._state(),
            f"Run {row['try']} to analyse, as computed by code:\n{json.dumps(facts, indent=1, default=str)}",
            "The per-field facts of this run and the error maps of its worst fields follow." if maps else
            "The error maps are missing for this run (it failed or left no maps), so the numbers are all there is.",
            "Say what the errors of this run show and what could cause them. Report errors, not settings: name no "
            "setting and no value to try next. End with the open question about the errors. Call submit_analysis once."])
        return [{"type": "text", "text": head}, *blocks]

    def _analyse(self, run):
        row = next((r for r in self.rows if r["try"] == run), None)
        if row is None:
            return f"Run {run} does not exist. Finished runs: {[r['try'] for r in self.rows] or 'none'}."
        holder = {}
        tool = self._submit_tool("submit_analysis", Analysis, holder, "Submit your analysis of the run's errors.")
        self.emit("step", step="analyse")
        _, error = self._sub_run("analyst", "analyse", [tool], self._analyst_content(row))
        self.emit("step", step="propose")
        if "obj" not in holder:
            return self._sub_failed("analyst", error or "it ended without calling submit_analysis")
        self.router.succeeded("analyst")
        data = {"run": run, **holder["obj"].model_dump()}
        self.memory.add("analysis", run, data)
        self.analyses.append(data)
        self.emit("analysis", analysis=data)
        return json.dumps(data, indent=1, ensure_ascii=False)

    # ------------------------------------------------------------------ research phase (before try 1)

    def research_phase(self):
        """Run the researcher once before try 1 with its own budget of RESEARCH_PHASE_CALLS literature calls and
        write its brief to memory. Skipped when literature is off, when a run exists, or when memory has a brief
        (a resume). After a crash in the phase, the rerun gets only the calls the phase has left."""
        if self.lit is None or self.rows or self.memory.entries("brief"):
            return
        self.emit("step", step="research_phase")
        self.lit.start_phase("research", RESEARCH_PHASE_CALLS)
        done = self.lit.try_summary(0)  # calls an interrupted phase already made (failed ones count, refused not)
        self.lit.calls = min(RESEARCH_PHASE_CALLS, sum(done.get(k, 0) for k in (
            "searches", "full_text_reads", "abstract_reads", "failed_calls")))
        text, findings = self._research(PHASE_QUESTION, "phase", step="research_phase",
                                        calls=RESEARCH_PHASE_MODEL_CALLS, try_number=0)
        brief = {"claims": (findings or {}).get("claims", []), "open": (findings or {}).get("open", []),
                 "failed_calls": self.lit.try_summary(0).get("failed_calls", 0)}
        if findings is None:  # no checked findings: say why, so the notes do not look like an empty search
            brief["researcher"] = (text.split(". Nothing was stored")[0][:300] if text.startswith("researcher failed")
                                   else "the researcher gave no checked findings")
        self.memory.add("brief", 0, brief)
        self.emit("brief", brief=brief)

    # ------------------------------------------------------------------ state

    def _ref(self):
        best = best_kept(self.rows)
        return (dict(best["config"]) if best else dict(B0_CONFIG)), (best["val"] if best else self.b0), best

    def _state(self, for_main=False):
        """The track's state. for_main adds the B3 model use, which only the main agent sees (R9: the
        sub-agents of B2 and B3 get the same prompts)."""
        cfg, ref, best = self._ref()
        short = {k: round(ref[k], 4) for k in ("iou_martensite", "frac_mae_pp", "recall_martensite",
                                               "boundary_err_rate", "small_regions_missed") if k in ref}
        runs = [{"run": r["try"], "change": r.get("change"), "hypothesis": (r.get("card") or {}).get("hypothesis"),
                 "status": r.get("status"), "iou_martensite": (r.get("val") or {}).get("iou_martensite"),
                 "frac_mae_pp": (r.get("val") or {}).get("frac_mae_pp"), "decision": r.get("decision"),
                 "verdict": (r.get("verdict") or {}).get("verdict"), "epochs": r.get("epochs"),
                 "loss_at": (r.get("curve") or {}).get("loss_at"),
                 "predicted_iou_gain": (r.get("card") or {}).get("expected_iou_gain"),  # C4
                 "actual_iou_gain": r.get("actual_iou_gain")} for r in self.rows]
        lit = str(self.lit.calls_left()) if self.lit is not None else "none (literature is off in this run)"
        due = due_skills(self.rows, self.tries, self.manifest)
        return "\n".join([
            f"Track {self.track}. Training runs left: {self.tries - len(self.rows)} of {self.tries}.",
            f"Current best configuration (a run changes this): {json.dumps(cfg)}",
            f"Its validation scores ({'best kept run' if best else 'B0 mean over seeds'}): {json.dumps(short)}",
            keep_rule_line(),  # C5: the numbers from mh3.config; the critic gets this state too
            f"Seed noise band (2 x B0 std): {json.dumps({k: round(v, 4) for k, v in self.noise.items()})}",
            f"Runs so far (epochs: trained in the 8 minutes; loss_at: training loss at 25, 50 and 75 % of the "
            f"time and at the end; predicted_iou_gain: the card's expected change of martensite IoU; "
            f"actual_iou_gain: the change against the reference of that run): {json.dumps(runs)}",
            f"Literature calls left before the next run: {lit}",
            f"On-demand skills that apply now: {', '.join(due) if due else 'none'}.",
            *([f"Model use per role and model so far: {json.dumps(self.router.stats())}"] if self.track == "B3" and for_main else []),
            self.memory.text(),
        ])

    # ------------------------------------------------------------------ tools of the main agent

    def _tools(self):
        from langchain_core.tools import StructuredTool, tool
        loop = self

        def run_experiment(**kw):
            return loop._run(CardSet(**kw))

        def ask_researcher(question, kind):
            if loop.lit.calls_left() <= 0:
                return "No literature calls left before the next run."
            loop.emit("step", step="research")
            text, _ = loop._research(question, kind)
            loop.emit("step", step="propose")
            return text

        def analyse_run(run):
            return loop._analyse(run)

        def choose_model(role: Literal["researcher", "analyst", "critic"], model: str, reason: str) -> str:
            return loop.router.choose(role, model, reason)

        @tool
        def show_state() -> str:
            """The current best configuration, its scores, all runs so far, what is left of the budget and the
            notes of this track."""
            return loop._state(for_main=True)

        @tool
        def inspect_errors(run: int) -> str:
            """Every validation field of a finished run, worst first: martensite IoU, true and predicted
            martensite fraction. Shows whether errors are spread out or come from a few fields."""
            row = next((r for r in loop.rows if r["try"] == run), None)
            return loop._fields_text(row) or f"run {run} has no per-field scores (failed, or not run yet)"

        @tool
        def finish(summary: str) -> str:
            """End the track: the budget is spent, or another run would not teach anything. Give a short summary."""
            loop.finished = summary
            return "Finished. Reply with one short line."

        tools = [StructuredTool.from_function(
            run_experiment, name="run_experiment", args_schema=CardSet,
            description="Run one experiment. Send two or three hypothesis cards that differ in strategy, each with "
                        "its menu changes. Code checks every card (menu, not run before, quotes verbatim from "
                        "passages the researcher returned, expected IoU gain at least the keep threshold, "
                        "interactions when it changes several settings, every passage id cited in evidence) and "
                        "drops a card that fails. A reviewer then checks the method of the cards left and picks one "
                        "to run. A rejection costs no run. The picked card uses one training run (8 min). Returns "
                        "the scores, the keep decision, the verdict on your prediction and where the errors sit."),
            StructuredTool.from_function(
                analyse_run, name="analyse_run", args_schema=RunNumber,
                description="Ask the analyst what the errors of a finished run show. It reads the run's scores, "
                            "where the errors sit and the notes of this track, and returns observations, candidate "
                            "causes and an open question about the errors. It names no setting. Uses no training run."),
            show_state, inspect_errors, finish]
        if self.track == "B3":  # B3 only (F1): the main agent sets the model of a sub-agent role
            tools.append(StructuredTool.from_function(
                choose_model, name="choose_model",
                description=f"Set the model for the next calls of one sub-agent role: researcher, analyst or critic. "
                            f"Allowed models: {', '.join(sorted(LADDER))}. Give the reason in one line. It goes into "
                            "the log. Your own model stays the same for the whole track. Uses no training run."))
        if self.lit is not None:
            tools.insert(0, StructuredTool.from_function(
                ask_researcher, name="ask_researcher", args_schema=ResearchQuestion,
                description="Ask the researcher one literature question. It searches and reads papers with the "
                            "literature calls left before the next run and returns claims with passage ids and "
                            "quotes that code has checked. Passages it read can be cited in a card. Code checks "
                            "every quote word for word."))
        return tools

    def _critique(self, shown, notes):
        """The critic reviews the cards in shown (list of (card, epochs_line)), numbered from 0 as shown.
        Returns (CardReview or None, error). submit_review records only a review that fits the cards shown;
        otherwise it answers with the problems, so the critic can try again within its call limit."""
        from langchain_core.tools import StructuredTool
        holder = {}

        def submit_review(**kw):
            review = CardReview(**kw)
            if problems := review_problems(review, len(shown), allow_none=not self.revised):
                return "Not recorded. Fix this and call submit_review again:\n- " + "\n- ".join(problems)
            holder["obj"] = review
            return "Recorded. Reply with one short line."
        tool = StructuredTool.from_function(submit_review, name="submit_review", args_schema=CardReview,
                                            description="Submit your review of the proposed cards and the card "
                                                        "you pick to run.")
        cards = "\n\n".join(f"Card {j}:\n{c.model_dump_json(indent=1)}\nFor card {j}, {line}"
                             for j, (c, line) in enumerate(shown))
        _, error = self._sub_run("critic", "critic", [tool],
                                 f"{self._state()}\n\nProposed cards for one run (author not shown), numbered from 0 "
                                 f"in the order shown. Only one can run.\nStrategy notes of the author: {notes}\n\n"
                                 f"{cards}")
        if "obj" in holder:
            self.router.succeeded("critic")
        else:
            self.router.failed("critic")
            self.emit("agent_failed", role="critic", reason=error or "it ended without a valid submit_review")
        return holder.get("obj"), error

    def _note_decision(self, row):
        self.memory.add("decision", row["try"], {"change": row.get("change"), "decision": row.get("decision"),
                                                 "reason": row.get("decision_reason")})

    def _check_card(self, card, cfg):
        """Code checks on one card (menu, repeat, evidence, Task 9 rules). Returns (problems, change, config,
        citations)."""
        try:
            change, config = card_config(card, cfg)
        except ValueError as e:
            return [str(e)], None, None, []
        problems, citations = [], []
        if not change or config == cfg:
            problems.append("the card changes nothing in the current best configuration")
        elif config in [r.get("config") for r in self.rows]:
            problems.append("this exact configuration was already run")
        if not card.evidence and not (card.own_reasoning or "").strip():
            problems.append("give evidence items or explain own_reasoning")
        if card.evidence and self.lit is None:
            problems.append("literature is off in this run: leave evidence empty and use own_reasoning")
        elif card.evidence:
            ev = self.lit.check_evidence([e.model_dump() | {"metric": card.metric, "direction": card.direction}
                                          for e in card.evidence])
            problems, citations = problems + ev.problems, ev.citations
        problems += card_rule_problems(card)  # E2, E3, E5: threshold, interactions, every passage cited
        return problems, change, config, citations

    def _note_review(self, data):
        """Every review of this try goes to the row (critique) and to memory (kind critique)."""
        self.critiques.append(data)
        self.memory.add("critique", len(self.rows) + 1, data)
        self.emit("critique", critique=data)

    def _reject(self, problems):
        self.rejected.append(problems)
        self.emit("check", tool="submit_card", ok=False, problems=problems)
        return "Rejected, no run used. Fix these and call run_experiment again:\n- " + "\n- ".join(problems)

    def _run(self, card_set):
        if self.finished is not None:
            return "The track is finished."
        if len(self.rows) >= self.tries:
            return "No training runs left. Call finish with your summary."
        cfg, ref, best = self._ref()
        valid, dropped = [], []  # valid: (index in the set, card, change, config, citations)
        for i, c in enumerate(card_set.cards):
            problems, change, config, citations = self._check_card(c, cfg)
            if problems:
                dropped += [f"card {i}: {p}" for p in problems]
            else:
                valid.append((i, c, change, config, citations))
        if not valid:
            self.router.note("main", rejected_cards=1)
            return self._reject(dropped)
        if dropped:  # the cards left go on; the dropped ones are logged and listed in the reply
            self.rejected.append(dropped)
            self.emit("check", tool="submit_card", ok=False, problems=dropped)
        self.emit("check", tool="submit_card", ok=True, problems=[])
        for _, c, *_ in valid:
            self.emit("card", card=c.model_dump())
        # C1: what the 8 minutes allow for each card's architecture and crop
        shown = [(c, self._epochs_line(config)) for _, c, _, config, _ in valid]
        index = [i for i, *_ in valid]  # the critic sees the cards left as 0..k; index maps back to the set
        dropped_text = ("Cards dropped by code (no run used):\n- " + "\n- ".join(dropped) + "\n") if dropped else ""
        seen_as = (f"The reviewer saw your cards {index} as cards {list(range(len(index)))}.\n") if dropped else ""

        self.emit("step", step="critic")
        review, error = self._critique(shown, card_set.strategy_notes)
        if review is None:  # a failed reviewer call is never read as approval: no run
            self._note_review({"verdict": "critic_failed", "issues": [], "error": error or "no valid submit_review"})
            self.emit("step", step="propose")
            return (f"{dropped_text}The reviewer failed: {error or 'it gave no valid review'}. No run used. "
                    "Call run_experiment again.")
        data = {**review.model_dump(), "choice": index[review.choice] if review.choice >= 0 else -1, "ran": index[max(review.choice, 0)],
                "shown": index}
        self._note_review(data)
        lines = "\n".join(f"For your card {index[j]}, {line}" for j, (_, line) in enumerate(shown))
        if review.verdict == "revise" and not self.revised:
            self.router.note("critic", rejected_cards=1)
            self.revised = True  # one revision per run; after that the run goes ahead with the card it picked
            self.emit("step", step="propose")
            return (f"{dropped_text}{seen_as}The reviewer asked for a revision (no run used):\n- "
                    + "\n- ".join(review.issues or ["no issue given"])
                    + f"\nReason: {review.ranking_reason}\n{lines}")
        pick = max(review.choice, 0)  # a second revise with no card chosen: the run goes ahead with card 0
        _, card, change, config, citations = valid[pick]
        epochs_line = shown[pick][1]
        ideas = list(dict.fromkeys(idea for c in card_set.cards for idea in c.outside_menu))

        row = self._train(len(self.rows) + 1, card, change, config, citations, ref, best)
        row["expected_epochs"] = expected_epochs(config, self.speed_table)
        # E1: every card of the set, the index of the card that ran and the review that picked it
        row.update(card_set=card_set.model_dump(), chosen=data["ran"], review=data, outside_menu=ideas)
        self.rows.append(row)
        append_row(self.track, row, self.results_dir)  # append, so a crash never loses earlier runs
        self._note_decision(row)  # after the logbook row; run_track writes it on resume if a crash came between
        for idea in row["outside_menu"]:  # E6
            self.memory.add("out_of_menu", row["try"], {"idea": idea})
        self.log(f"[{self.track}] run {row['try']}: {row['status']} {row['decision']} ({row['decision_reason']}); "
                 f"LLM ${row['llm']['cost_usd']:.3f}")
        self.emit("try_end", attempt=row["try"], status=row["status"], decision=row["decision"], llm=row["llm"],
                  wall_seconds=row["wall_seconds"])
        if self.lit is not None and len(self.rows) < self.tries:
            self.lit.start_try(len(self.rows) + 1)  # a fresh 4 literature calls before the next run
        self.emit("step", step="propose")
        out = {"headline": self._headline(row, ref, best), "ran_card": data["ran"],
               "review": {k: data[k] for k in ("verdict", "issues", "ranking_reason")},
               "before_the_run": epochs_line}
        if dropped:  # the critic's card numbers count only the cards left: original index -> shown index
            out.update(cards_dropped_by_code=dropped, reviewer_saw_as={i: j for j, i in enumerate(index)})
        out.update({k: row.get(k) for k in ("status", "decision", "decision_reason", "verdict", "errors", "epochs",
                                            "curve")})
        out.update(scores=row["val"], runs_left=self.tries - len(self.rows))
        return json.dumps(out, indent=1, default=str) + self._due_skill_text()

    # ------------------------------------------------------------------ training facts (C1)

    @staticmethod
    def _load_speed_table(summary_path):
        """The speed table next to the B0 summary, or None when it is missing or from another GPU than B0."""
        table = load_speed_table(os.path.join(os.path.dirname(os.path.abspath(summary_path)), SPEED_TABLE))
        b0 = b0_device(summary_path)
        if table and b0 and table.get("device") and table["device"] != b0:
            return None
        return table

    def _epochs_line(self, config):
        if self.speed_table is None:
            return "expected epochs: not measured on this platform"
        n = expected_epochs(config, self.speed_table)
        m = expected_epochs(B0_CONFIG, self.speed_table)
        return (f"expected epochs in the 8 minutes: {n if n is not None else 'not measured for this combination'} "
                f"(B0: {m if m is not None else 'not measured'})")

    def _results_root(self):
        return self.results_dir or os.environ.get("MH3_RESULTS", os.path.join(REPO, "results"))

    def _run_dir(self, res):
        """Where the runner left the run: its own run_dir, else <results_dir>/runs/<run_id>."""
        return getattr(res, "run_dir", "") or os.path.join(self._results_root(), "runs", res.run_id)

    # ------------------------------------------------------------------ heat guard (GPU below MH3_MAX_GPU_C)

    @staticmethod
    def _gpu_temp():
        import subprocess
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout
            return max(float(x) for x in out.split())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None  # no NVIDIA GPU: nothing to guard

    def _wait_cool(self):
        """Hold the next run until the GPU is below max_gpu_c. Waits as long as it takes."""
        limit = self.max_gpu_c
        while limit and (temp := self._gpu_temp()) is not None and temp >= limit:
            self.emit("cooldown", reason=f"GPU at {temp:.0f} C, waiting for < {limit:.0f} C before the next run")
            time.sleep(30)

    def _heat_watchdog(self, stop):
        """During training: pause the training process at the limit, resume 4 C below it."""
        try:
            import psutil
        except ImportError:
            self.emit("cooldown", reason="psutil missing: no pause during training, only the start gate")
            return
        limit, paused = self.max_gpu_c, []
        while not stop.wait(5):
            temp = self._gpu_temp()
            if temp is None:
                return
            if not paused and temp >= limit:
                paused = [p for p in psutil.process_iter(["cmdline"])
                          if any("train.py" in c for c in (p.info["cmdline"] or [])) and "--run-dir" in (p.info["cmdline"] or [])]
                for p in paused:
                    p.suspend()
                if paused:
                    self.emit("cooldown", reason=f"GPU at {temp:.0f} C: training paused")
            elif paused and temp <= limit - 4:
                for p in paused:
                    try:
                        p.resume()
                    except psutil.NoSuchProcess:
                        pass
                self.emit("cooldown", reason=f"GPU at {temp:.0f} C: training resumed")
                paused = []
        for p in paused:  # never leave a process suspended
            try:
                p.resume()
            except psutil.NoSuchProcess:
                pass

    def _headline(self, row, ref, best):
        """One line that says what happened and why decision and verdict can differ."""
        if row["status"] != "ok":
            return f"run {row['try']} failed (it counts as a run): {row['decision_reason'][:200]}"
        m = "iou_martensite"
        d, band = row["val"][m] - ref[m], self.noise.get(m, 0)
        where = f"kept run {best['try']}" if best else "B0 mean"
        return (f"run {row['try']}: {m} {row['val'][m]:.4f} vs {ref[m]:.4f} ({where}) = {d:+.4f}, "
                f"{'inside' if abs(d) <= band else 'outside'} the seed noise band ±{band:.4f}. Decision by the team "
                f"keep rule (+0.005 IoU, fraction error at most 0.5 pp worse): {row['decision'].upper()}. "
                f"Your prediction ({(row.get('verdict') or {}).get('metric')}): {(row.get('verdict') or {}).get('verdict')}.")

    def _train(self, t, card, change, config, citations, ref, best):
        self.emit("try_start", track=self.track, attempt=t, config=config, reference=ref, noise=self.noise)
        self.emit("step", step="train")
        self.emit("train_start", change=change, config=config)
        sources = [c["passage"] for c in citations] or ["own reasoning"]
        wait = self.cooldown_s - (time.time() - self._last_run_end)
        if self._last_run_end and wait > 0:
            self.emit("cooldown", seconds=round(wait))
            time.sleep(wait)
        self._wait_cool()
        stop = threading.Event()
        if self.max_gpu_c:
            threading.Thread(target=self._heat_watchdog, args=(stop,), daemon=True).start()
        if self.tracer:
            from mh3.agent.trace import watch_training
            runs = os.path.join(self.results_dir or os.environ.get("MH3_RESULTS", os.path.join(REPO, "results")), "runs")
            threading.Thread(target=watch_training, args=(self.tracer, runs, stop, time.time() - 1), daemon=True).start()
        try:
            res = self.runner(config, self.track, seed=0, idea=card.hypothesis[:120], sources=sources,
                              actor=f"agent-{self.track}", **({"results_dir": self.results_dir} if self.results_dir else {}))
        finally:
            stop.set()
            self._last_run_end = time.time()
        val = {k: v for k, v in (res.val or {}).items() if k != "per_image"} if res.val else None
        curve = training_curve(self._run_dir(res)) if res.run_id else None
        self.emit("train_end", status=res.status, run_id=res.run_id, gpu_seconds=res.gpu_seconds, val=val, error=res.error,
                  curve=curve)
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "track": self.track, "try": t, "seed": 0, "loop": "v2",
               "actor": f"agent-{self.track}", "human_minutes": 0, "run_id": res.run_id, "status": res.status,
               "val": val, "gpu_seconds": res.gpu_seconds, "change": change, "config": config,
               "epochs": curve["epochs"] if curve else None, "curve": curve,
               "run_dir": self._run_dir(res) if res.run_id else None,
               "card": card.model_dump(), "hypothesis": card.hypothesis, "sources": sources, "citations": citations,
               "outside_menu": list(card.outside_menu), "actual_iou_gain": None,
               "critique": self.critiques, "rejected_cards": self.rejected,
               "analyses": self.analyses}  # the analyst's answers on earlier runs, made while this run was planned
        if res.status != "ok":
            row.update(decision="failed", decision_reason=(res.error or "")[-600:], verdict=None)
        else:
            keep, reason = keep_change(val, ref)
            row["actual_iou_gain"] = round(val["iou_martensite"] - ref["iou_martensite"], 6)  # C4
            row.update(decision="keep" if keep else "revert",
                       decision_reason=reason + (f" (vs kept run {best['try']})" if best else " (vs B0 mean over seeds)"),
                       verdict=verdict(card.model_dump(), ref, val, self.noise),
                       errors=error_pattern(res.val, ref, self.noise), per_image=res.val.get("per_image"))
            if self.lit is not None:
                row["outcomes"] = self.lit.record_outcome(t, ref, val, citations)
        self.emit("step", step="verdict")
        self.emit("verdict", decision=row["decision"], reason=row["decision_reason"], verdict=row["verdict"])
        if self.lit is not None:
            row["literature"] = self.lit.try_summary(t)
        row["llm"] = self.meter.since(self.calls0)
        row["llm_by_step"] = self.meter.since(self.calls0, by="step")  # cost per step (G3)
        row["model_choices"] = self.router.log[self.routes0:]
        row["skills_used"], row["skills_missing"] = sorted(self.skills_used), sorted(self.skills_missing)
        row["wall_seconds"] = round(time.perf_counter() - self.t0, 1)
        # the next row counts from here
        self.calls0, self.routes0, self.t0 = len(self.meter.calls), len(self.router.log), time.perf_counter()
        self.critiques, self.rejected, self.revised, self.analyses = [], [], False, []
        return row

    # ------------------------------------------------------------------ the track

    def run_track(self):
        self.rows = read_rows(self.track, self.results_dir)
        noted = {e["try"] for e in self.memory.entries("decision")}
        for row in self.rows:  # a crash between a logbook row and its decision entry: write the decision now
            if row.get("try") not in noted:
                self._note_decision(row)
        self.finished, self.revised, self.critiques, self.rejected, self.analyses = None, False, [], [], []
        self.calls0, self.routes0, self.t0 = 0, 0, time.perf_counter()
        self.emit("track_start", track=self.track, tries=self.tries, done=len(self.rows), b0_summary=self.summary_path,
                  memory=self.memory.path)
        if len(self.rows) < self.tries:
            self.research_phase()
            if self.lit is not None:
                self.lit.start_try(len(self.rows) + 1)
            how = ("Ask the researcher with ask_researcher when you need the literature. " if self.lit is not None
                   else "Literature is off in this run, so plan from your own reasoning. ")
            self.emit("step", step="propose")
            self._agent("main", self._tools(), self._state(for_main=True) + self._due_skill_text() + "\n\n" + how +
                        "Run an experiment with run_experiment. After a run, call analyse_run to learn what its errors "
                        "show, and plan the next run from that. Call finish when the budget is spent or a further run "
                        "would not teach anything.", MAIN_CALLS, "propose", middleware=MAIN_MIDDLEWARE)
            if len(self.rows) < self.tries and self.finished is None:
                self.log(f"[{self.track}] the agent stopped with {self.tries - len(self.rows)} run(s) unused")
        best = best_kept(self.rows)
        self.emit("track_end", track=self.track, finished=self.finished, analyses=self.analyses,
                  best=best and {"try": best["try"], "change": best["change"], "val": best["val"]})
        return best
