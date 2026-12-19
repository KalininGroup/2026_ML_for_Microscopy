#!/usr/bin/env python
"""Run the vision-only TEM operator agent on the digital twin.

The agent plans its own protocol for each task: the planner writes a protocol (name, objective, constraints,
steps with visual success criteria) in the same format as protocols/*.yaml, saves it as
runs/<ts>/protocol_taskNN.yaml, and the operator/verifier execute it. Example protocols are only shown to the
planner as references for format and level of detail.

    python run_agent.py                                             # open the twin, wait for tasks in the console
    python run_agent.py --task "set Scherzer defocus and spread the beam for coherence"
    python run_agent.py --task "..." --task "..." --no-linger        # batch: plan + run the tasks, then exit
    python run_agent.py --protocol protocols/03_au_hrtem.yaml       # run a fixed (example) protocol first
    python run_agent.py --model opus --planner-model opus --verifier-model sonnet
    python run_agent.py --task "..." --refine-rounds 3                # up to 3 refined reruns if it fails
    python run_agent.py --refine-from runs/<ts>/run_task02.json      # refine a failed task from an earlier session

Constraints (instruments/*.yaml + the protocol's own) are never broken silently: the planner or the operator asks
the supervisor (Allow / Deny in the console, or y/n in the terminal); an allowed waiver holds for that task only.
A failed task (or --protocol run) is refined: the planner analyses what went wrong (step outcomes, verifier issues,
last actions) and writes an improved protocol from the current state, up to --refine-rounds times (default 2;
per task in the console).
The browser and console stay open for more tasks until "End session", 'quit' in the terminal, or Ctrl+C.
"""

from __future__ import annotations

import argparse
import faulthandler
import signal
import sys
import time
from pathlib import Path

import dspy

from tem_agent import ClaudeCLILM, Protocol, TEMOperatorAgent, TEMTwinEnv, find_claude_cli, write_report
from tem_agent.live import EventBus, LiveConsole
from tem_agent.protocol import Instrument, load_examples
from tem_agent.session import (TaskPlanner, failure_digest, load_failed_run, start_terminal_reader, summarize,
                               task_session)

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    if hasattr(signal, "SIGUSR1"):  # `kill -USR1 <pid>` prints every thread's stack (debugging hangs)
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instrument", default=str(HERE / "instruments" / "tem_twin.yaml"),
                    help="instrument profile: URL, operator manual, general safety constraints")
    ap.add_argument("--task", action="append", default=[], metavar="TEXT",
                    help="a task for the planner (repeatable; run in order)")
    ap.add_argument("--protocol", default=None, help="optional fixed protocol YAML to run before any task")
    ap.add_argument("--steps", nargs="*", default=None, help="with --protocol: run only these step ids")
    ap.add_argument("--examples", default=str(HERE / "protocols"),
                    help="folder of example protocols shown to the planner (format reference)")
    ap.add_argument("--no-examples", action="store_true", help="plan without example protocols")
    ap.add_argument("--no-survey", action="store_true",
                    help="skip the full read-only survey of the instrument UI before the first plan (the planner "
                         "can still request targeted surveys)")
    ap.add_argument("--refine-rounds", type=int, default=2, metavar="N",
                    help="if a task fails, refine its protocol and rerun it up to N times (0 = no reruns; "
                         "also applies to a failed --protocol run)")
    ap.add_argument("--refine-from", default=None, metavar="RUN_JSON",
                    help="a failed run from an earlier session (runs/<ts>/run_taskNN.json): the planner analyses "
                         "why it failed and writes a refined protocol, rerun up to --refine-rounds times")
    ap.add_argument("--url", default=None, help="override the twin URL (e.g. another lab: ...#01-illumination)")
    ap.add_argument("--model", default="sonnet", help="operator model for `claude --model` (sonnet, opus, ...)")
    ap.add_argument("--verifier-model", default=None, help="verifier model (default: same as --model)")
    ap.add_argument("--planner-model", default=None, help="planner model (default: same as --verifier-model)")
    ap.add_argument("--effort", default=None, help="claude --effort level (low/medium/high/...)")
    ap.add_argument("--claude-cli", default=None, help="path to the claude binary (default: auto-detect)")
    ap.add_argument("--headless", action="store_true", help="no browser window (software GL; much slower)")
    ap.add_argument("--runs-dir", default=str(HERE / "runs"))
    ap.add_argument("--no-ui", action="store_true", help="do not start the live web console")
    ap.add_argument("--ui-port", type=int, default=8765, help="live console port (localhost only)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the console in a browser tab")
    ap.add_argument("--no-linger", action="store_true", help="batch mode: exit once the protocol and the --task "
                                                              "tasks are done")
    ap.add_argument("--skip-protocol", action="store_true", help=argparse.SUPPRESS)  # old flag: now the default
    args = ap.parse_args(argv)

    instrument = Instrument.load(args.instrument)
    if args.url:
        instrument.url = args.url
    protocol = Protocol.load(args.protocol).with_instrument(instrument) if args.protocol else None
    if protocol and args.url:
        protocol.url = args.url
    if args.steps and not protocol:
        ap.error("--steps needs --protocol")

    can_ask = not args.no_ui or sys.stdin.isatty()   # is there a human who can answer / give tasks?
    linger = not args.no_linger and can_ask
    refine_from = None
    if args.refine_from:
        if args.refine_rounds < 1:
            ap.error("--refine-from needs --refine-rounds >= 1")
        refine_from = load_failed_run(args.refine_from, instrument)
    if not protocol and not args.task and not refine_from and not linger:
        ap.error("nothing to do: give --task or --protocol (or run interactively without --no-linger)")

    cli = args.claude_cli or find_claude_cli()
    operator_lm = ClaudeCLILM(args.model, cli_path=cli, effort=args.effort)
    verifier_lm = ClaudeCLILM(args.verifier_model or args.model, cli_path=cli, effort=args.effort)
    planner_model = args.planner_model or args.verifier_model or args.model
    planner_lm = verifier_lm if planner_model == (args.verifier_model or args.model) else \
        ClaudeCLILM(planner_model, cli_path=cli, effort=args.effort)
    # ChatAdapter: one LM call per decision ("[[ ## field ## ]]" output, also parsed live by the console).
    # DSPy 3.5's default adapter made Claude answer in a format it then failed to parse, doubling every call.
    dspy.configure(lm=operator_lm, adapter=dspy.ChatAdapter())

    run_dir = Path(args.runs_dir) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"claude CLI : {cli}\ninstrument : {instrument.name} ({protocol.url if protocol else instrument.url})\n"
          f"protocol   : {protocol.name if protocol else '(planned per task)'}\nrun dir    : {run_dir}")

    lms = list({id(lm): lm for lm in (operator_lm, verifier_lm, planner_lm)}.values())
    bus = EventBus()
    bus.can_answer = can_ask
    if refine_from:   # first job: the refinement of the stored failure
        bus.tasks.put(("task", refine_from[0], {"rounds": args.refine_rounds, "first_round": 1,
                                                "prior_attempts": refine_from[1]}))
    for t in args.task:
        bus.tasks.put(("task", t, {}))
    console = None
    if not args.no_ui:
        console = LiveConsole(bus, run_dir, port=args.ui_port).start(open_browser=not args.no_browser)
        print(f"live console: {console.url}")

    env = TEMTwinEnv(url=protocol.url if protocol else instrument.url, headless=args.headless, run_dir=run_dir)
    agent = TEMOperatorAgent(env, protocol or Protocol(name="(no protocol yet)").with_instrument(instrument),
                             operator_lm=operator_lm, verifier_lm=verifier_lm, reporter_lm=verifier_lm,
                             run_dir=run_dir, bus=bus)

    def on_delta(kind, text):  # tokens as the model writes them -> live chat bubbles
        bus.publish("delta", role=agent.current_role, stream=kind, text=text)

    def on_complete(info):
        agent._emit("lm_call", role=agent.current_role, model=info["model"], duration_s=info["duration_s"],
                    calls_total=sum(lm.engine.calls for lm in lms),
                    cost_total=round(sum(lm.total_cost_usd for lm in lms), 4))

    for lm in lms:
        lm.engine.on_delta, lm.engine.on_complete = on_delta, on_complete

    def totals():
        return sum(lm.engine.calls for lm in lms), sum(lm.total_cost_usd for lm in lms)

    result, task_results, pending = None, {}, []
    try:
        env.start()
        if can_ask:
            start_terminal_reader(bus)
        if protocol:
            result = agent(only_steps=args.steps)
            result.lm_calls, result.cost_usd = totals()
            report = write_report(result, run_dir)
            agent._emit("run_end", passed=result.passed, steps_total=len(result.steps),
                        steps_passed=sum(r.status == "passed" for r in result.steps), lm_calls=result.lm_calls,
                        cost_usd=round(result.cost_usd, 4), duration_s=result.duration_s,
                        report_markdown=result.report_markdown, report_path=str(report),
                        report_file=report.name, json_file="run.json")
            print("\n" + "=" * 70)
            for r in result.steps:
                print(f"  {r.status.upper():7} {r.id:18} actions={r.actions_used:<3} "
                      f"{r.verifier.get('evidence', r.note)[:90]}")
            print(f"OVERALL: {'PASSED' if result.passed else 'FAILED'} | LM calls {result.lm_calls} | "
                  f"cost ${result.cost_usd:.2f} | report: {report}")
            stopped = any("stopped by supervisor" in (r.note or "") for r in result.steps)
            if not result.passed and args.refine_rounds > 0 and not stopped:
                # hand the failed protocol to the planner: it refines it from the current state
                pending.append(("task", f"Complete the protocol '{protocol.name}'. Objective: {protocol.objective.strip()}",
                                {"rounds": args.refine_rounds, "first_round": 1,
                                 "prior_attempts": [failure_digest(protocol, result, 0)]}))

        if linger or pending or not bus.tasks.empty():
            history = [summarize(result, f"RESULT (protocol '{protocol.name}')")] if result else []
            examples = "(no examples)" if args.no_examples else load_examples(args.examples)
            if linger and console is not None:
                print(f"\nThe microscope stays open. Give the agent tasks at {console.url}")
            task_results = task_session(agent, TaskPlanner(examples, auto_survey=not args.no_survey), planner_lm, instrument, bus, run_dir, history,
                                        cost_fn=totals, exit_when_idle=not linger,
                                        refine_rounds=max(0, args.refine_rounds), pending=pending)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        env.close()
        if console is not None:
            console.stop()
    calls, cost = totals()
    print(f"session closed | LM calls {calls} | cost ${cost:.2f} | run dir: {run_dir}")
    # exit 0 only if every job ended passed; a failed --protocol run counts as passed if its refinement (task 1) passed
    outcomes = dict(task_results)
    if pending and result is not None:
        refined = outcomes.pop(1, None)
        result_ok = bool(refined and refined.passed)
    else:
        result_ok = result is None or result.passed
    ok = result_ok and all(r is not None and r.passed for r in outcomes.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
