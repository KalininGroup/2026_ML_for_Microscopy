"""The agent loop for B2 and B3 (T5). Design and decisions: docs/t5-agent-design.md.

One try:  propose (main agent, may ask the researcher sub-agent) -> code checks the card (menu, history,
quotes) -> critic (method only, may send it back once) -> run (8 min on the GPU) -> code scores, applies
the keep rule and gives the verdict on the prediction -> analyst interprets -> one logbook row.

Code owns everything that must not depend on an LLM: the try budget, the menu, the literature cap
(Nick's session), the keep rule, the verdict, the noise band and the logbook. The LLMs only decide.
The loop resumes from the logbook, so a crash or a restart never repeats or loses a try.
"""

import json
import os
import threading
import time

from mh3._deps import append_row, read_rows
from mh3.agent.card import AnalysisV1 as Analysis, Critique, HypothesisCard, card_config, verdict
from mh3.agent.models import Router, UsageMeter, make_model
from mh3.config import B0_CONFIG, KEEP_MAX_FRAC_MAE_WORSE_PP, KEEP_MIN_IOU_GAIN, SEARCH_SPACE, keep_change

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SKILLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")
BRIEFING = os.path.join(REPO, "docs", "briefing", "briefing.md")
B0_SUMMARY = os.path.join(REPO, "results", "split_v2", "b0_summary.json")

TRIES = 4                 # team decision, 17 Dec
PROPOSAL_ATTEMPTS = 3     # submit_card calls per proposal round (rejected cards are fixed in the same run)
CRITIC_ROUNDS = 1         # a "revise" sends the card back once
MODEL_CALLS = {"main": 12, "researcher": 10, "critic": 3, "analyst": 3}
RESEARCHER_CALLS = 2      # ask_researcher per proposal round; the 4 literature calls per try are capped in code


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


SKILLS_BY_ROLE = {"main": ["propose", "research"], "researcher": ["research"],
                  "critic": ["critic"], "analyst": ["analyse"]}


def noise_band(summary_path=B0_SUMMARY):
    """2 x B0 std per score: the 'within noise' rule of the report (plan T4)."""
    try:
        s = json.load(open(summary_path))
    except OSError:
        return {}
    return {k: 2 * v["std"] for k, v in s.items() if isinstance(v, dict) and "std" in v}


def b0_mean(summary_path=B0_SUMMARY):
    try:
        s = json.load(open(summary_path))
    except OSError:
        return None
    return {k: v["mean"] for k, v in s.items() if isinstance(v, dict) and "mean" in v}


def b0_device(summary_path):
    """The GPU the B0 runs trained on (scripts/summarize_track.py), or None for an old summary without it."""
    try:
        with open(summary_path) as fh:
            return json.load(fh).get("device")
    except OSError:
        return None


def check_platform(summary_path, device):
    """Seed noise differs between GPUs, so B0's reference and band only hold on B0's own platform (B1).
    Passes when either side is unknown."""
    ref = b0_device(summary_path)
    if ref and device and ref != device:
        raise RuntimeError(f"B0 summary is from {ref}, this run trains on {device}: make a B0 on this platform first")


def best_kept(rows):
    """Same rule as scripts/run_experiment.py."""
    kept = [r for r in rows if r.get("decision") == "keep" and r.get("val")]
    return max(kept, key=lambda r: r["val"]["iou_martensite"]) if kept else None


def error_pattern(val, ref, noise):
    """Pattern checks in code, not by eye: differences, which are inside noise, where the errors sit."""
    scal = {k: v for k, v in val.items() if isinstance(v, (int, float))}
    diff = {k: round(v - ref[k], 4) for k, v in scal.items() if isinstance(ref.get(k), (int, float))}
    out = {"vs_reference": diff, "within_noise": sorted(k for k in diff if abs(diff[k]) <= noise.get(k, 0))}
    per = [p for p in val.get("per_image", []) if p.get("frac_gt") == p.get("frac_gt")]  # drop NaN
    if per:
        per.sort(key=lambda p: p["iou_martensite"])
        out["worst_fields"] = [{"id": p["id"], "iou_martensite": round(p["iou_martensite"], 3),
                                "true_fraction": round(p["frac_gt"], 3), "pred_fraction": round(p["frac_pred"], 3)}
                               for p in per[:5]]
        by_gt = sorted(per, key=lambda p: p["frac_gt"])
        third = max(1, len(by_gt) // 3)
        groups = {"low": by_gt[:third], "mid": by_gt[third:-third] or by_gt, "high": by_gt[-third:]}
        out["signed_fraction_error_pp_by_true_fraction"] = {
            g: round(100 * sum(p["frac_pred"] - p["frac_gt"] for p in ps) / len(ps), 2) for g, ps in groups.items()}
    return out


def state_text(track, rows, best_cfg, ref_val, noise, tries_left, analysis):
    tried = [{"try": r["try"], "change": r.get("change"), "hypothesis": (r.get("card") or {}).get("hypothesis"),
              "status": r.get("status"), "iou_martensite": (r.get("val") or {}).get("iou_martensite"),
              "frac_mae_pp": (r.get("val") or {}).get("frac_mae_pp"), "decision": r.get("decision"),
              "verdict": (r.get("verdict") or {}).get("verdict"), "epochs": r.get("epochs")} for r in rows]
    changed = {k for r in rows for k in (r.get("change") or {})}
    untried = {k: [o for o in opts if o != B0_CONFIG[k]] for k, opts in SEARCH_SPACE.items() if k not in changed}
    return "\n".join([
        f"Track {track}. Tries left: {tries_left}.",
        f"Current best configuration (the next try changes this): {json.dumps(best_cfg)}",
        f"Its validation scores (the reference for the keep rule): {json.dumps(ref_val)}",
        f"Seed noise band (2 x B0 std) per score: {json.dumps({k: round(v, 4) for k, v in noise.items()})}",
        f"Keep threshold: martensite IoU at least +{KEEP_MIN_IOU_GAIN} over the reference, and frac_mae_pp at most "
        f"{KEEP_MAX_FRAC_MAE_WORSE_PP} pp worse.",
        f"Settings no try has changed yet (B0 value left out): {json.dumps(untried)}",
        f"Logbook so far (epochs = epochs trained in the fixed training time; B0 about 265): {json.dumps(tried)}",
        f"Analysis of the last try: {json.dumps(analysis) if analysis else 'none yet'}",
    ])


class AgentLoop:
    """run_track() runs the remaining tries of one track. Everything external is injectable for tests."""

    def __init__(self, track, lit=None, runner=None, model_factory=make_model, tries=TRIES,
                 b2_model=None, results_dir=None, summary_path=B0_SUMMARY, skills_dir=SKILLS, log=print,
                 tracer=None, role_models=None):
        assert track in ("B2", "B3"), "the agent loop runs the agent tracks B2 and B3"
        if runner is None:
            from mh3.runner import run_experiment as runner
        self.track, self.lit, self.runner, self.tries = track, lit, runner, tries
        self.model_factory, self.results_dir, self.log = model_factory, results_dir, log
        self.router = Router(track, role_models=role_models, **({"b2_model": b2_model} if b2_model else {}))
        self.tracer = tracer
        self.emit = tracer.emit if tracer else (lambda *a, **k: None)
        self.meter = UsageMeter()
        self.noise, self.b0 = noise_band(summary_path), b0_mean(summary_path)
        self.summary_path = summary_path
        self.system = _read(BRIEFING)
        self.skills_dir = skills_dir
        self.skills_used, self.skills_missing = set(), set()

    def _skills(self, role):
        """The role's skill texts, read fresh each call. Missing files are skipped and recorded."""
        texts = []
        for name in SKILLS_BY_ROLE[role]:
            path = os.path.join(self.skills_dir, f"{name}.md")
            if os.path.exists(path):
                texts.append(_read(path))
                self.skills_used.add(name)
                self.emit("skill", role=role, skill=name, chars=len(texts[-1]))
            else:
                self.skills_missing.add(name)
                self.emit("skill_missing", role=role, skill=name)
        return texts

    # ------------------------------------------------------------------ one LLM role

    def _agent(self, role, tools, user_text):
        from langchain.agents import create_agent
        from langchain.agents.middleware import ModelCallLimitMiddleware, ModelRetryMiddleware, ToolCallLimitMiddleware

        name = self.router.pick(role)
        self.emit("agent_start", role=role, model=name, why=self.router.log[-1]["why"],
                  tools=[t.name for t, _ in tools])
        model = self.model_factory(name, role, self.meter)
        limits = [ToolCallLimitMiddleware(tool_name=t.name, run_limit=n) for t, n in tools if n]
        agent = create_agent(model, [t for t, _ in tools],
                             system_prompt="\n\n".join([self.system, *self._skills(role)]),
                             middleware=[ModelCallLimitMiddleware(run_limit=MODEL_CALLS[role], exit_behavior="end"),
                                         ModelRetryMiddleware(max_retries=2), *limits])
        self.emit("prompt", role=role, text=user_text)
        result = agent.invoke({"messages": [{"role": "user", "content": user_text}]},
                              {"callbacks": [self.tracer], "metadata": {"mh3_role": role}} if self.tracer else None)
        msgs = result.get("messages", [])
        text = msgs[-1].text if msgs and hasattr(msgs[-1], "text") else ""
        self.emit("agent_end", role=role, text=text)
        return text

    def _submit_tool(self, name, schema, check, holder, description):
        from langchain_core.tools import StructuredTool

        def submit(**kw):
            obj = schema(**kw)
            problems = check(obj) if check else []
            self.emit("check", tool=name, ok=not problems, problems=problems)
            if problems:
                holder.setdefault("rejected", []).append(problems)
                return "Rejected, nothing was run. Fix these and submit again:\n- " + "\n- ".join(problems)
            holder["obj"] = obj
            return "Accepted. You are done: reply with one short line."
        return StructuredTool.from_function(submit, name=name, description=description, args_schema=schema,
                                            handle_tool_error=True, handle_validation_error=True)

    def _researcher_tool(self, replies):
        from langchain_core.tools import tool
        from mh3.literature import langchain_tools

        @tool
        def ask_researcher(question: str) -> str:
            """Ask the research assistant one literature question. It searches and reads papers (at most 4
            literature calls per try in total) and returns passage ids with verbatim quotes."""
            lit_tools = [(t, 0) for t in langchain_tools(self.lit)]
            left = self.lit.calls_left()
            answer = self._agent("researcher", lit_tools,
                                 f"Question: {question}\nLiterature calls left this try: {left}.") or "No answer."
            replies.append(f"Question: {question}\nReply: {answer}")
            return answer
        return ask_researcher

    # ------------------------------------------------------------------ the steps of one try

    def _propose(self, state, best_cfg, rows, feedback, previous=""):
        holder = {"research": []}
        tried_cfgs = [r.get("config") for r in rows if r.get("config")]

        def check(card):
            try:
                change, cfg = card_config(card, best_cfg)
            except ValueError as e:
                return [str(e)]
            problems = []
            if not change or cfg == best_cfg:
                problems.append("the card changes nothing in the current best configuration")
            elif cfg in tried_cfgs:
                problems.append("this exact configuration was already run; see the logbook")
            if card.evidence and self.lit is None:
                problems.append("literature is off in this run: leave evidence empty and use own_reasoning")
            elif self.lit is not None:
                # an outcome is scored only for quotes about a setting this try changes, not for counter-evidence
                items = [e.model_dump() | ({"metric": card.metric, "direction": card.direction}
                                           if e.supports.strip() in change else {}) for e in card.evidence]
                ev = self.lit.check_evidence(items or ["own reasoning"])
                problems += ev.problems
                holder["citations"] = ev.citations
            if not card.evidence and not (card.own_reasoning or "").strip():
                problems.append("give evidence items or explain own_reasoning")
            return problems

        tools = [(self._submit_tool("submit_card", HypothesisCard, check, holder,
                                    "Submit the hypothesis card for this try. Code checks it before any run."),
                  PROPOSAL_ATTEMPTS)]
        if self.lit is not None:
            tools.append((self._researcher_tool(holder["research"]), RESEARCHER_CALLS))
        text = state + previous + ("\n\nFeedback on your previous card:\n- " + "\n- ".join(feedback) if feedback else "")
        self._agent("main", tools,
                    text + "\n\nPlan the next try and submit it with submit_card.")
        (self.router.succeeded if "obj" in holder else self.router.failed)("main")
        return holder

    def _critique(self, state, card):
        holder = {}
        tools = [(self._submit_tool("submit_review", Critique, None, holder, "Submit your review."), 2)]
        self._agent("critic", tools,
                    f"{state}\n\nProposed try (author not shown):\n{card.model_dump_json(indent=1)}")
        (self.router.succeeded if "obj" in holder else self.router.failed)("critic")
        return holder.get("obj")

    def _analyse(self, state, card, numbers):
        holder = {}
        tools = [(self._submit_tool("submit_analysis", Analysis, None, holder, "Submit your analysis."), 2)]
        self._agent("analyst", tools,
                    f"{state}\n\nThe try's card:\n{card.model_dump_json(indent=1) if card else 'none'}\n\n"
                    f"Computed by code:\n{json.dumps(numbers, indent=1)}")
        (self.router.succeeded if "obj" in holder else self.router.failed)("analyst")
        return holder["obj"].model_dump() if "obj" in holder else None

    # ------------------------------------------------------------------ the track

    def run_track(self):
        rows = read_rows(self.track, self.results_dir)
        analysis = rows[-1].get("analysis") if rows else None
        self.emit("track_start", track=self.track, tries=self.tries, done=len(rows), b0_summary=self.summary_path)
        for t in range(len(rows) + 1, self.tries + 1):
            row = self._one_try(t, rows, analysis)
            append_row(self.track, row, self.results_dir)  # append, so a crash never loses earlier tries
            rows.append(row)
            analysis = row.get("analysis")
            self.log(f"[{self.track}] try {t}: {row['status']} {row['decision']} "
                     f"({row['decision_reason']}); LLM ${row['llm']['cost_usd']:.3f}")
        best = best_kept(rows)
        self.emit("track_end", track=self.track, best=best and {"try": best["try"], "change": best["change"],
                                                                 "val": best["val"]})
        return best

    def _one_try(self, t, rows, analysis):
        t0, calls0, routes0 = time.perf_counter(), len(self.meter.calls), len(self.router.log)
        self.skills_used, self.skills_missing = set(), set()
        best = best_kept(rows)
        best_cfg = dict(best["config"]) if best else dict(B0_CONFIG)
        ref_val = best["val"] if best else self.b0
        ref_short = {k: round(ref_val[k], 4) for k in ("iou_martensite", "frac_mae_pp", "recall_martensite",
                                                        "boundary_err_rate", "small_regions_missed") if k in ref_val}
        if self.lit is not None:
            self.lit.start_try(t)
        state = state_text(self.track, rows, best_cfg, ref_short, self.noise, self.tries - t + 1, analysis)
        self.emit("try_start", track=self.track, attempt=t, config=best_cfg, reference=ref_short, noise=self.noise)

        held, feedback, previous, critique, critiques, research, rejected = {}, None, "", None, [], [], []
        for rnd in range(CRITIC_ROUNDS + 1):
            self.emit("step", step="propose", round=rnd)
            held = self._propose(state, best_cfg, rows, feedback, previous)
            research += held["research"]
            rejected += held.get("rejected", [])  # every round, not only the last one
            card = held.get("obj")
            if card is None:
                break
            self.emit("card", card=card.model_dump())
            self.emit("step", step="critic", round=rnd)
            critique = self._critique(state, card)
            self.emit("critique", critique=critique.model_dump() if critique else None)
            critiques.append(critique.model_dump() if critique else None)
            if not critique or critique.verdict == "go" or rnd == CRITIC_ROUNDS:
                break
            feedback = ["A reviewer asked for a revision:"] + critique.issues
            # the revise round is a fresh conversation: without its card and the researcher's quotes the
            # agent can only drop its evidence, not repair it
            previous = "\n\nYour previous card:\n" + card.model_dump_json(indent=1) + "".join(
                "\n\nWhat the researcher returned for it (these passages can still be cited):\n" + r for r in research)

        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "track": self.track, "try": t, "seed": 0,
               "actor": f"agent-{self.track}", "human_minutes": 0, "critique": critiques,
               "rejected_cards": rejected}
        card = held.get("obj")
        if card is None:  # decision D7: counts as a try, like a crash
            row.update(status="failed", decision="failed", run_id=None, val=None, gpu_seconds=0.0, change={},
                       config=best_cfg, card=None, verdict=None, hypothesis="", sources=[],
                       decision_reason="no valid hypothesis card after the allowed attempts")
        else:
            change, config = card_config(card, best_cfg)
            sources = [c["passage"] for c in held.get("citations", [])] or ["own reasoning"]
            self.emit("step", step="train")
            self.emit("train_start", change=change, config=config)
            stop = threading.Event()
            if self.tracer:
                from mh3.agent.trace import watch_training
                runs = os.path.join(self.results_dir or os.environ.get("MH3_RESULTS", os.path.join(REPO, "results")), "runs")
                threading.Thread(target=watch_training, args=(self.tracer, runs, stop, time.time() - 1),
                                 daemon=True).start()
            try:
                res = self.runner(config, self.track, seed=0, idea=card.hypothesis[:120], sources=sources,
                                  actor=row["actor"], **({"results_dir": self.results_dir} if self.results_dir else {}))
            finally:
                stop.set()
            self.emit("train_end", status=res.status, run_id=res.run_id, gpu_seconds=res.gpu_seconds,
                      val={k: v for k, v in (res.val or {}).items() if k != "per_image"}, error=res.error)
            val = {k: v for k, v in (res.val or {}).items() if k != "per_image"} if res.val else None
            row.update(run_id=res.run_id, status=res.status, val=val, gpu_seconds=res.gpu_seconds,
                       change=change, config=config, card=card.model_dump(), hypothesis=card.hypothesis,
                       sources=sources, citations=held.get("citations", []))
            try:
                if not res.run_dir:
                    raise OSError("no run folder")
                with open(os.path.join(res.run_dir, "train_meta.json")) as fh:
                    row["epochs"] = json.load(fh).get("epochs")
            except (OSError, TypeError, ValueError):
                row["epochs"] = None
            if res.status != "ok":
                row.update(decision="failed", decision_reason=(res.error or "")[-600:], verdict=None)
                numbers = {"status": "failed", "error_tail": (res.error or "")[-1500:]}
            else:
                keep, reason = keep_change(val, ref_val)
                row.update(decision="keep" if keep else "revert",
                           decision_reason=reason + ("" if best else " (vs B0 mean over seeds)"),
                           verdict=verdict(card.model_dump(), ref_val, val, self.noise))
                numbers = {"decision": row["decision"], "decision_reason": row["decision_reason"],
                           "epochs": row["epochs"], "reference_epochs": (best or {}).get("epochs") or "B0: about 265",
                           "prediction_verdict": row["verdict"], **error_pattern(res.val, ref_val, self.noise)}
                if self.lit is not None:
                    row["outcomes"] = self.lit.record_outcome(t, ref_val, val, held.get("citations", []))
            self.emit("verdict", decision=row["decision"], reason=row["decision_reason"], verdict=row["verdict"])
            self.emit("step", step="analyse")
            row["analysis"] = self._analyse(state, card, numbers)
            self.emit("analysis", analysis=row["analysis"])
        if self.lit is not None:
            row["literature"] = self.lit.try_summary(t)
        row["llm"] = self.meter.since(calls0)
        row["model_choices"] = self.router.log[routes0:]
        row["skills_used"], row["skills_missing"] = sorted(self.skills_used), sorted(self.skills_missing)
        row["wall_seconds"] = round(time.perf_counter() - t0, 1)
        self.emit("try_end", attempt=t, status=row["status"], decision=row["decision"], llm=row["llm"],
                  wall_seconds=row["wall_seconds"])
        return row
