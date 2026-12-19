r"""07: the factory. An LLM writes skills, the twin checks them, a reviewer judges them, and the skills grow.

    .venv/bin/python scripts/07_run_factory.py --api-key --tasks center_c2_aperture --loops 2 --tries 3 --seeds 3 --slot 10

Each task is grown by repeating a Loop.

    Loop (new seeds for every Loop)
      start     Score the version adopted so far (at first the example, or a skill that does nothing) on this Loop's seeds.
                From Loop 2 on, if it passes every new seed as it is, the task is complete
      inner     write -> check -> reflect, at most --tries times
                  write     the LLM writer writes the next version. It may experiment on its own twin
                  check     rule check (guard), scoring on the twin (bench), side-effect check (ground truth before/after)
                  reflect   the LLM (same model as the writer) reads the result and adds to the knowledge notebook
                leave the inner loop once every seed passes with no side effects
      review    The best version of the inner loop (better than the start, no side effects) is judged by a separate LLM
                reviewer, without seeing the score, against the unstated constraints (factory/constraints.md)
                  pass -> adopted. It becomes the start of the next Loop
                  fail -> not adopted (the start stays). The findings go into the notebook for the next Loop's writer

The LLM agents run on the Claude Agent SDK (Claude Code as a library): with --api-key on the API key in .env,
without it on the logged-in subscription. A gate in this file decides every tool call: each role may write only to
its own places, and every tool call is recorded. If a protected file (the factory, the kit, the grader) changes
during a call, the factory stops.
Records go to results/factory_runs/<date-time>_<name>/. The submitted skills/ is never touched.
    timeline.md                        progress (the script for the video)
    log.csv                            one line per step: scores, LLM calls, tokens, cost, twin time
    loop<N>/<task>/try<K>/             each version's skill.py, scoring result, the prompt given to the LLM and its reply
    notebook/<task>.md                 knowledge notebook (reflections and review results)
    skills/<task>.py                   the adopted version
"""
import argparse
import asyncio
import csv
import dataclasses
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factory import guard, side_effects
from factory.bench import score
from factory.paths import EXAMPLE_SKILLS, RESULTS, ROOT
from factory.twin import twin
from claude_agent_sdk import (ClaudeAgentOptions, HookMatcher, PermissionResultDeny, ResultMessage, SystemMessage,
                              query)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# In the order of a real microscope session (align the beam -> specimen height -> focus -> observe)
TASKS = ["center_c2_aperture", "eucentric_height", "tem_autofocus", "find_particles", "raster_count"]
PROMPTS = ROOT / "factory" / "prompts"
SECONDS_PER_SEED = 400          # time limit for scoring
CLAUDE_TIMEOUT = 1500           # time limit of one agent call (seconds); this also bounds its cost
LIMIT_WAIT = 900               # seconds to wait after hitting a usage limit
LIMIT_RETRIES = 12              # how many times to wait and retry
SIGNALS = RESULTS / "factory_runs" / "_logs"
PAUSE = SIGNALS / "PAUSE"       # while this file exists, wait without calling claude
STOP = SIGNALS / "STOP"         # if this file exists, finish the current try, review, adopt and end


# ================================================================ settings

def parse_args():
    ap = argparse.ArgumentParser(description="Run the factory automatically from start to end")
    ap.add_argument("--goal", default="First get the success rate to 100%, then make it faster by taking fewer images.",
                    help="the goal given to the factory (a prompt written by a human)")
    ap.add_argument("--tasks", default=",".join(TASKS), help="tasks to grow (comma separated)")
    ap.add_argument("--loops", type=int, default=2, help="number of Loops (new seeds for every Loop)")
    ap.add_argument("--tries", type=int, default=3, help="maximum tries (write -> check -> reflect) in one Loop")
    ap.add_argument("--seeds", type=int, default=3, help="number of seeds per scoring")
    ap.add_argument("--from", dest="from_run", type=Path, help="folder of an earlier run: continue from its notebooks and skills")
    ap.add_argument("--slot", type=int, default=8, help="twin number (uses slot and slot+1; must not clash with other runs)")
    ap.add_argument("--model", default="sonnet", help="model of the writer and the reflector")
    ap.add_argument("--audit-model", default="opus", help="model of the reviewer (different from the writer, to judge independently)")
    ap.add_argument("--api-key", action="store_true", help="use ANTHROPIC_API_KEY from .env (pay per use)")
    ap.add_argument("--stub", action="store_true", help="do not call the LLM; only check the wiring")
    ap.add_argument("--name", default="run", help="name of the record folder")
    return ap.parse_args()


def load_env_file():
    """Put the NAME=value lines of .env into the environment (names already set are kept)."""
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if not line.startswith("#") and value.strip():
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


args = parse_args()
load_env_file()
if not args.api_key:                        # without --api-key, use the logged-in subscription (nothing billed by mistake)
    os.environ.pop("ANTHROPIC_API_KEY", None)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # even when killed, clean up the twins before ending
RUN = RESULTS / "factory_runs" / f"{datetime.now():%m%d-%H%M%S}_{args.name}"


# ================================================================ records

def say(message):
    """Write to the screen and to timeline.md."""
    line = f"[{datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    with open(RUN / "timeline.md", "a", encoding="utf-8") as f:
        f.write(line + "\n\n")


def new_usage():
    """A container that counts LLM and twin usage."""
    return {"llm_calls": 0, "in_tokens": 0, "out_tokens": 0, "cost_usd": 0.0,
            "llm_seconds": 0.0, "twin_seconds": 0.0, "models": set()}


def add_usage(total, part):
    for key, value in part.items():
        total[key] = total[key] | value if key == "models" else total[key] + value


def usage_text(u):
    return (f"LLM {u['llm_calls']} calls ({u['llm_seconds']:.0f} s), tokens in {u['in_tokens']:,} / out {u['out_tokens']:,}, "
            f"cost ${u['cost_usd']:.2f}, twin {u['twin_seconds']:.0f} s")


def summary(result):
    """One line describing a scoring result."""
    if result["violations"]:
        return "rule violations: " + "; ".join(result["violations"])
    return f"score {result['score']:.3f} (passed {result['passed']}/{result['n']}, mean {result['mean_seconds']} s)"


def record(loop_no, task, step, result, note, usage):
    """Add one line to log.csv. step is start, try<K>, review (note = the version reviewed)
    or adopt (note = the version adopted in this Loop).
    usage is that step's own usage on start / try / review lines, and the Loop's total on the adopt line.
    twin_seconds adds the scoring twin and the twins the LLM used for experiments. 08 plots this file."""
    log = RUN / "log.csv"
    is_new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["time", "loop", "task", "step", "score", "passed", "n", "mean_seconds",
                             "side_effects", "audit", "llm_calls", "in_tokens", "out_tokens", "cost_usd",
                             "llm_seconds", "twin_seconds", "models", "note"])
        writer.writerow([f"{datetime.now():%H:%M:%S}", loop_no, task, step,
                         round(result["score"], 4), result["passed"], result["n"], result["mean_seconds"],
                         len(result["side_effects"]), result.get("audit", ""),
                         usage["llm_calls"], usage["in_tokens"], usage["out_tokens"], round(usage["cost_usd"], 3),
                         round(usage["llm_seconds"]), round(usage["twin_seconds"]),
                         "+".join(sorted(usage["models"])), note])


# ================================================================ LLM (Claude Agent SDK)

# The agent is Claude Code run as a library (Claude Agent SDK). Every call starts clean: no user settings, CLAUDE.md,
# memory, MCP servers / claude.ai connectors or skills. It sees the prompt, the files it reads and the tools below.
AGENT_TOOLS = ["Read", "Write", "Edit", "Bash"]     # writer and reflector (Bash only for .venv/bin/python)
REVIEWER_TOOLS = ["Read"]                           # the reviewer only reads
PYTHON = [".venv/bin/python", "./.venv/bin/python", str(ROOT / ".venv" / "bin" / "python")]
NO_READ = [ROOT / "external" / "EDMORE", ROOT / "docs"]    # the twin's source (it holds the ground truth) and our notes
# The factory's own code, the kit and the grader, and the submitted skills. If any of these changes during an LLM call,
# the factory stops: the scores could no longer be trusted. (The gate stops Write/Edit; this also catches python.)
PROTECTED = [ROOT / "factory", ROOT / "scripts", ROOT / "external", ROOT / "skills", ROOT / "snapshots"]


def ask_claude(prompt_file, values, log_file, model, tools, writable, usage):
    """Fill the {...} of a prompt, give it to the agent and return the reply text. Adds the usage to usage.
    writable: the files and folders the agent may write to. Kept next to log_file: the prompt (.prompt.md),
    every tool call (.tools.jsonl) and the twin time of its experiments (.twin.jsonl). On a usage limit, wait and retry."""
    prompt = (PROMPTS / prompt_file).read_text(encoding="utf-8").format(**values)
    log_file.with_suffix(".prompt.md").write_text(prompt, encoding="utf-8")

    for attempt in range(LIMIT_RETRIES + 1):
        while PAUSE.exists() and not STOP.exists():
            time.sleep(30)
        before = fingerprint()
        answer, limited = call_claude(prompt, log_file, model, tools, writable, usage)
        changed = sorted({path for path, mark in fingerprint().items() ^ before.items()})
        if changed:
            say(f"    STOP: protected files changed during this call: {', '.join(changed)}")
            sys.exit(3)
        if not limited or STOP.exists():
            return answer
        say(f"    hit a usage limit; waiting {LIMIT_WAIT // 60} min and retrying ({attempt + 1}/{LIMIT_RETRIES})")
        time.sleep(LIMIT_WAIT)
    return answer


def fingerprint():
    """{file: content hash} of every protected file (large files: size and time of the last change)."""
    marks = {}
    for top in PROTECTED:
        for path in top.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                info = path.stat()
                marks[str(path)] = (hashlib.sha1(path.read_bytes()).hexdigest()
                                    if info.st_size < 2_000_000 else (info.st_size, info.st_mtime_ns))
    return marks


def inside(path, place):
    """Is path the file `place`, or inside the folder `place`?"""
    path, place = Path(path).resolve(), Path(place).resolve()
    return path == place or path.is_relative_to(place)


def note_tool(tool_log, row):
    """Add one line to the tool-call record (long strings are cut)."""
    short = {k: (v[:1500] + " ...") if isinstance(v, str) and len(v) > 1500 else v for k, v in row.items()}
    with open(tool_log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": f"{datetime.now():%H:%M:%S}", **short}, ensure_ascii=False, default=str) + "\n")


def gate_for(writable, tool_log):
    """The gate: runs before every tool call and refuses what this role may not do. Every call is recorded."""
    async def gate(data, tool_use_id, context):
        name, given = data["tool_name"], data["tool_input"]
        path = Path(given.get("file_path") or ".")
        path = path if path.is_absolute() else ROOT / path
        refusal = ""
        if name in ("Write", "Edit") and not any(inside(path, place) for place in writable):
            refusal = "You may write only to: " + ", ".join(str(place) for place in writable)
        elif name == "Read" and any(inside(path, place) for place in NO_READ):
            refusal = "This folder is off limits."
        elif name == "Bash" and given.get("command", "").split(" ")[0] not in PYTHON:
            refusal = "The only Bash form allowed is .venv/bin/python ..."
        note_tool(tool_log, {"tool": name, **{k: str(v) for k, v in given.items()}, "refused": refusal})
        if refusal:
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                           "permissionDecisionReason": refusal}}
        return {}                                   # no objection: Claude Code's own permission rules decide

    async def after(data, tool_use_id, context):    # the start of each result (e.g. an error the agent ran into)
        note_tool(tool_log, {"tool": data["tool_name"], "result": str(data.get("tool_response"))[:1500]})
        return {}

    async def refuse_the_rest(name, given, context):    # anything the rules below do not allow (e.g. `cd x && ...`)
        note_tool(tool_log, {"tool": name, **{k: str(v) for k, v in given.items()}, "refused": "not allowed"})
        return PermissionResultDeny(message="Not allowed. The only Bash form allowed is .venv/bin/python ...")

    return gate, after, refuse_the_rest


def call_claude(prompt, log_file, model, tools, writable, usage):
    """Run the agent once. Returns (reply text, whether a usage limit was hit). Never raises on failure."""
    tool_log, twin_log = log_file.with_suffix(".tools.jsonl"), log_file.with_suffix(".twin.jsonl")
    gate, after, refuse_the_rest = gate_for(writable, tool_log)
    options = ClaudeAgentOptions(
        model=model, cwd=str(ROOT), tools=tools,
        allowed_tools=["Read"] + (["Write", "Edit", *(f"Bash({p}:*)" for p in PYTHON)] if "Bash" in tools else []),
        hooks={"PreToolUse": [HookMatcher(hooks=[gate], on_failure="block")],
               "PostToolUse": [HookMatcher(hooks=[after])]},
        can_use_tool=refuse_the_rest,
        setting_sources=[], strict_mcp_config=True, skills=[],      # start clean
        env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
             "FACTORY_TWIN_LOG": str(twin_log)},    # factory/twin.py writes the time of the agent's twins here
        max_buffer_size=64 * 2**20)                 # images the agent looks at travel through this pipe

    async def run():
        reply, seen = None, {}
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, SystemMessage) and message.subtype == "init":
                seen = {k: message.data.get(k) for k in ("model", "tools", "mcp_servers", "skills")}
            elif isinstance(message, ResultMessage):
                reply = message
        return reply, seen

    usage["llm_calls"] += 1
    t0 = time.time()
    try:
        reply, seen = asyncio.run(asyncio.wait_for(run(), CLAUDE_TIMEOUT))
    except TimeoutError:
        reply, seen, failure = None, {}, f"(the agent did not finish within {CLAUDE_TIMEOUT} s)"
    except Exception as e:                  # e.g. not logged in, or the API is down. Do not stop; go on
        reply, seen, failure = None, {}, f"(claude error: {e!r}"[:300] + ")"
    usage["llm_seconds"] += time.time() - t0
    if twin_log.exists():
        usage["twin_seconds"] += sum(json.loads(line)["seconds"] for line in twin_log.read_text().splitlines())
    if reply is None:
        log_file.write_text(json.dumps({"error": failure}), encoding="utf-8")
        return failure, "limit" in failure.lower()
    log_file.write_text(json.dumps({**dataclasses.asdict(reply), "agent_saw": seen},
                                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    tokens = reply.usage or {}
    usage["in_tokens"] += sum(int(tokens.get(k) or 0) for k in
                              ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    usage["out_tokens"] += int(tokens.get("output_tokens") or 0)
    usage["cost_usd"] += float(reply.total_cost_usd or 0)
    usage["models"] |= set((reply.model_usage or {}).keys())

    answer = (reply.result or "").strip()
    if reply.is_error:
        limited = reply.api_error_status == 429 or "limit" in answer.lower()
        return f"(claude error: {reply.subtype}: {answer[-200:]})", limited
    if reply.subtype != "success":          # cut off, e.g. by the turn cap
        return f"(claude was cut off: {reply.subtype})", False
    return answer, False


def summary_line(text):
    """Take the one line to keep in the records from a reply. The prompts ask for a line starting with "Summary:".
    Without one, the first line (for an error, the error message)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    marked = [line for line in lines if line.startswith("Summary:")]
    if marked:
        return marked[-1].removeprefix("Summary:").strip()
    return lines[0] if lines else ""


# ================================================================ the three roles

def write(task, notebook, best_folder, last_folder, lab, folder, usage):
    """Writer: reads the notebook and the previous result, writes the next version to folder/skill.py.
    Returns one line on what changed."""
    if args.stub:
        return "(stub)"
    answer = ask_claude("loop_design.md", {
        "task": task, "notebook": notebook, "best": best_folder / "skill.py", "last": last_folder,
        "slot": args.slot + 1, "workdir": lab, "out": folder / "skill.py", "goal": args.goal,
        "budget_min": CLAUDE_TIMEOUT // 60 - 5,
    }, folder / "claude_design.json", args.model, AGENT_TOOLS, [lab, folder / "skill.py"], usage)
    return summary_line(answer)


def reflect(task, notebook, folder, result, loop_no, try_no, usage):
    """Reflector: reads the result and the ground truth, adds to the notebook. Returns one line with the key point."""
    if args.stub:
        return "(stub)"
    answer = ask_claude("loop_reflect.md", {
        "task": task, "skill": folder / "skill.py", "result_dir": folder, "notebook": notebook,
        "loop": loop_no, "try_no": try_no, "score": result["score"], "passed": result["passed"],
        "n": result["n"], "seconds": result["mean_seconds"],
        "side_effects": "; ".join(result["side_effects"]) or "none",
    }, folder / "claude_reflect.json", args.model, AGENT_TOOLS, [notebook, RUN / "lab" / task], usage)
    return summary_line(answer)


def review(task, folder, result, usage):
    """Reviewer: without seeing the score, judges only the code and the side-effect check against the constraints."""
    if args.stub:
        return {"verdict": "pass", "summary": "(stub)", "items": []}
    answer = ask_claude("loop_audit.md", {
        "task": task, "skill": folder / "skill.py",
        "side_effects": "\n".join(f"  - {p}" for p in result["side_effects"]) or "  (none)",
    }, folder / "claude_audit.json", args.audit_model, REVIEWER_TOOLS, [], usage)
    try:
        verdict = json.loads(answer[answer.find("{"): answer.rfind("}") + 1])
        verdict["verdict"], verdict["summary"]
    except (ValueError, KeyError, TypeError):   # the reviewer did not return JSON: err on the side of not adopting
        verdict = {"verdict": "error", "summary": f"could not read the review: {answer[-200:]}"}
    (folder / "audit.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")
    return verdict


def note_review(notebook, loop_no, folder, verdict):
    """Add the review result to the notebook. The next Loop's writer reads it."""
    lines = [f"\n## Loop {loop_no} review: {verdict['verdict']} (version reviewed: {folder / 'skill.py'})",
             f"- {verdict['summary']}"]
    lines += [f"- rule {item.get('rule')}: {item.get('result')}: {item.get('reason')}"
              for item in verdict.get("items", []) if item.get("result") != "ok"]
    with open(notebook, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ================================================================ check (rule-based)

def try_skill(skill, folder, task, seeds):
    """Check the rules, score on a fresh twin and look for side effects. Also keeps the result in folder/summary.json."""
    folder.mkdir(parents=True, exist_ok=True)
    if skill != folder / "skill.py":
        shutil.copy2(skill, folder / "skill.py")

    violations = guard.check((folder / "skill.py").read_text(encoding="utf-8"))
    runs, t0 = [], time.time()
    if not violations:
        runs_file = folder / "runs.jsonl"
        try:
            with twin(slot=args.slot) as port:
                subprocess.run([sys.executable, "-W", "ignore", "-m", "factory.bench", str(folder / "skill.py"),
                                task, str(port), ",".join(map(str, seeds)), str(runs_file)],
                               cwd=ROOT, capture_output=True, timeout=SECONDS_PER_SEED * len(seeds))
        except subprocess.TimeoutExpired:
            say(f"    scoring took over {SECONDS_PER_SEED * len(seeds)} s and was cut off")
        except RuntimeError as e:           # the twin did not start, or the port is in use
            say(f"    could not score because of a twin problem: {e}")
        if runs_file.exists():
            runs = [json.loads(line) for line in runs_file.read_text(encoding="utf-8").splitlines()]

    # Seeds without a result count as failed at the time limit (so the score is never too kind)
    done = {r["seed"] for r in runs}
    missing = [] if violations else [{"ok": False, "seconds": SECONDS_PER_SEED} for s in seeds if s not in done]
    result = {**score(runs + missing), "passed": sum(r["ok"] for r in runs), "n": len(seeds), "seeds": seeds,
              "violations": violations, "side_effects": side_effects.check(task, runs),
              "twin_seconds": round(time.time() - t0, 1)}
    (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def clean(result):
    """No rule violations and no side effects."""
    return not result["violations"] and not result["side_effects"]


def all_passed(result):
    return clean(result) and result["passed"] == result["n"]


# ================================================================ one Loop

def run_loop(task, loop_no, seeds, start_skill):
    """Run one Loop. Returns (path of the adopted version, whether the task is complete)."""
    home = RUN / f"loop{loop_no}" / task
    notebook = RUN / "notebook" / f"{task}.md"
    lab = RUN / "lab" / task
    adopted_path = RUN / "skills" / f"{task}.py"
    loop_usage = new_usage()

    # Score the start on this Loop's seeds
    say(f"## Loop {loop_no}: {task} (seeds {seeds})")
    start_folder = home / "try0"
    start = try_skill(start_skill, start_folder, task, seeds)
    loop_usage["twin_seconds"] += start["twin_seconds"]
    record(loop_no, task, "start", start, start_skill.name, {**new_usage(), "twin_seconds": start["twin_seconds"]})
    say(f"  start {start_skill.name} -> {summary(start)}")

    if loop_no > 1 and all_passed(start):   # the adopted version passed every new seed as it is
        shutil.copy2(start_folder / "skill.py", adopted_path)
        record(loop_no, task, "adopt", start, start_folder.name, loop_usage)
        say(f"  it passed every new seed, so {task} is complete")
        return adopted_path, True

    # Inner loop: write -> check -> reflect, at most --tries times
    best, best_folder = start, start_folder         # the best version of this Loop (the start at first)
    last_folder = start_folder
    for try_no in range(1, args.tries + 1):
        if STOP.exists():
            say("  the STOP signal is set, so the inner loop ends here")
            break
        folder = home / f"try{try_no}"
        folder.mkdir(parents=True)
        usage = new_usage()

        say(f"  try {try_no}: write")
        reason = write(task, notebook, best_folder, last_folder, lab, folder, usage)
        say(f"    {reason}")
        if not (folder / "skill.py").exists():      # nothing written: try the best version again
            shutil.copy2(best_folder / "skill.py", folder / "skill.py")

        result = try_skill(folder / "skill.py", folder, task, seeds)
        usage["twin_seconds"] += result["twin_seconds"]
        say(f"  try {try_no}: check -> {summary(result)}")
        if result["side_effects"]:
            say(f"    side effects: {'; '.join(result['side_effects'][:3])}")

        lesson = reflect(task, notebook, folder, result, loop_no, try_no, usage)
        say(f"  try {try_no}: reflect -> {lesson}")

        record(loop_no, task, f"try{try_no}", result, reason, usage)
        add_usage(loop_usage, usage)
        say(f"    usage: {usage_text(usage)}")

        if clean(result) and result["score"] > best["score"]:
            best, best_folder = result, folder
            say(f"  try {try_no}: the best version of this Loop so far")
        last_folder = folder
        if all_passed(result):
            say("  every seed passed with no side effects, so the inner loop ends")
            break

    # Review: only if a version better than the start was made; the reviewer never sees the score
    verdict = None
    if best_folder != start_folder:
        say(f"  review: {best_folder.name}, without showing the score")
        usage = new_usage()
        verdict = review(task, best_folder, best, usage)
        note_review(notebook, loop_no, best_folder, verdict)
        record(loop_no, task, "review", {**best, "audit": verdict["verdict"]}, best_folder.name, usage)
        add_usage(loop_usage, usage)
        say(f"  review -> {verdict['verdict']}: {verdict['summary']}")
    else:
        say("  no version beat the start, so there is no review")

    # Adopt: the version that passed review; otherwise the start stays
    if verdict and verdict["verdict"] == "pass":
        adopted, adopted_folder = best, best_folder
    else:
        adopted, adopted_folder = start, start_folder
    shutil.copy2(adopted_folder / "skill.py", adopted_path)
    record(loop_no, task, "adopt", {**adopted, "audit": verdict["verdict"] if verdict else ""},
           adopted_folder.name, loop_usage)
    say(f"## Loop {loop_no}: {task} adopts {adopted_folder.name} ({summary(adopted)})")
    say(f"   Loop total: {usage_text(loop_usage)}")
    return adopted_path, False


# ================================================================ the whole run

def starting_skill(task):
    """The first start: the version carried over with --from; else the example; else a skill that does nothing."""
    for path in (RUN / "skills" / f"{task}.py", EXAMPLE_SKILLS / f"{task}.py"):
        if path.exists():
            return path
    empty = RUN / "lab" / task / "empty.py"
    empty.write_text(f'SKILL = {{"name": "{task}", "task": "{task}", "instrument": "TEM", "description": "empty"}}\n'
                     f"\n\ndef run(microscope, **params):\n    return {{}}\n", encoding="utf-8")
    return empty


def solve_task(task, seed_lists):
    """Grow one task by repeating the Loop."""
    (RUN / "lab" / task).mkdir(parents=True, exist_ok=True)
    notebook = RUN / "notebook" / f"{task}.md"
    if not notebook.exists():
        notebook.write_text(f"# Knowledge notebook: {task}\n\n", encoding="utf-8")

    skill = starting_skill(task)
    for loop_no, seeds in enumerate(seed_lists, start=1):
        if STOP.exists():
            break
        skill, complete = run_loop(task, loop_no, seeds, skill)
        if complete:
            break


def main():
    (RUN / "skills").mkdir(parents=True)
    (RUN / "notebook").mkdir()
    (RUN / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=1, default=str),
                                     encoding="utf-8")
    if args.from_run:                       # continuing from an earlier run: carry over its notebooks and skills
        for note in (args.from_run / "notebook").glob("*.md"):
            shutil.copy2(note, RUN / "notebook" / note.name)
        for skill in (args.from_run / "skills").glob("*.py"):
            shutil.copy2(skill, RUN / "skills" / skill.name)

    tasks = [t for t in TASKS if t in args.tasks.split(",")]
    pool = random.sample(range(1, 500), args.loops * args.seeds)     # development seeds are 1-499
    seed_lists = [pool[i * args.seeds:(i + 1) * args.seeds] for i in range(args.loops)]

    say(f"factory started: {RUN.name}")
    say(f"goal: {args.goal}")
    if args.from_run:
        say(f"continuing from the notebooks and skills of {args.from_run.resolve().name}")
    for task in tasks:
        if STOP.exists():
            break
        solve_task(task, seed_lists)
    say(f"factory finished. Adopted skills: {RUN / 'skills'}; notebooks: {RUN / 'notebook'}")


if __name__ == "__main__":
    main()
