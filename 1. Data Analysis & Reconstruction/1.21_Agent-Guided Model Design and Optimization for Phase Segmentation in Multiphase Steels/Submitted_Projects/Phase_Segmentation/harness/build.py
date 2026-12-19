"""Build harness/registry/: every agent configuration that ran on real data, and everything its runs left behind.

One data layer, two readers: harness/index.html (the dashboard) and any analysis agent read the same files.
Sources: git (the code each run used), the hub results folder, the Colab results on the review-notes branch.

    python harness/build.py [--hub ../hub-results-17-dec]     # everything, from scratch
    python harness/build.py --register v3.0.0                 # one version in place; no hub folder needed
"""

import argparse
import ast
import dataclasses
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "registry")

COLAB_BRANCH = "origin/docs/review-notes-17-dec"
LIBRARY_BRANCH = "origin/docs/t7-method-skills"

# A version is a harness that ran on the real data with a real API key and was scored. Earlier states
# (v0.1 skeleton, v1.0, PR #47 dry runs) and loop v2 never did, so they are not versions here.
VERSIONS = {
    "v1.2.0": {
        "commit": "27d829f", "branch": "exp/t5-method",
        "title": "Loop v1 with PR #50: cite for and against, critic checks uncited claims",
        "pinning": "Colab runs started 11:55 UTC, after 27d829f (10:04 UTC) and before f942426 (12:31 UTC). "
                   "Colab B2 run 2 started 13:14 UTC and may have pulled f942426/73564da: the logbook cannot tell, "
                   "and those commits do not change agent behaviour.",
    },
    "v1.2.1": {
        "commit": "3923a17", "branch": "run/final-17-dec",
        "title": "v1.2.0 plus two logging fixes; the official hub run",
        "pinning": "Hub checkout verified with git log on the hub before the run (3923a17).",
    },
    # Registered before its first run, so its configuration is on record for the comparison run.
    # commit None: built from the working tree. Set the commit the hub checks out, then rerun --register.
    "v3.0.0": {
        "commit": None, "branch": "feat/t5-t7-harness-v1-3", "loop": "v2", "base": "v1.2.1",
        "status": "registered, runs pending (comparison run on the hub V100)",
        "title": "Loop v2: one main agent session per track, researcher, analyst and critic as sub-agents, "
                 "track memory, research phase, 2-3 cards per try, T7 skills",
        "pinning": "No run yet. The comparison run against v1.2.1 on the hub V100 (seed 0, 4 tries, 8 min) is next.",
    },
}
PENDING = {k for k, v in VERSIONS.items() if v.get("status", "").startswith("registered")}
CHANGES = {  # v1.2.1 vs v1.2.0, by category; read from `git diff 27d829f 3923a17 -- src/mh3`
    "v1.2.1": [
        {"category": "logging", "commit": "f942426", "file": "src/mh3/agent/loop.py",
         "what": "rejected_cards in the logbook now holds the rejected cards of every propose round, not only the last",
         "changes_behaviour": False},
        {"category": "evidence", "commit": "73564da", "file": "src/mh3/literature/session.py",
         "what": "the quote outcome (did a cited passage's expectation come true) is scored only for quotes of the card "
                 "that was run, not for quotes of rejected or revised cards of the same try",
         "changes_behaviour": False},
    ],
}
# v3.0.0 vs v1.2.1: one entry per decision letter of docs/superpowers/plans/2026-12-18-harness-v3.md
with open(os.path.join(HERE, "changes-v3.0.0.json"), encoding="utf-8") as _fh:
    CHANGES["v3.0.0"] = json.load(_fh)
# Agent = (harness version, model per role). B2 and B3 are the two model tuples.
TRACKS = {"B2": "one model for every role", "B3": "a model per role"}

# Runs. Times are UTC (Colab and the hub both run on UTC).
RUNS = [
    {"id": "colab-B0", "platform": "colab", "gpu": "NVIDIA L4", "track": "B0", "version": None,
     "src": "results/colab_l4", "note": "B0 baseline, 3 seeds, no agent"},
    {"id": "colab-B2-r1", "platform": "colab", "gpu": "NVIDIA L4", "track": "B2", "version": "v1.2.0",
     "src": "results/colab_l4"},
    {"id": "colab-B3", "platform": "colab", "gpu": "NVIDIA L4", "track": "B3", "version": "v1.2.0",
     "src": "results/colab_l4"},
    {"id": "colab-B2-r2", "platform": "colab", "gpu": "NVIDIA L4", "track": "B2", "version": "v1.2.0",
     "src": "results/colab_l4_b2_run2", "note": "a second B2 run with the same code: shows run-to-run spread"},
    {"id": "hub-B0", "platform": "hub", "gpu": "Tesla V100-SXM2-32GB", "track": "B0", "version": None,
     "src": "results-final", "note": "B0 baseline, 3 seeds, no agent"},
    {"id": "hub-B2", "platform": "hub", "gpu": "Tesla V100-SXM2-32GB", "track": "B2", "version": "v1.2.1",
     "src": "results-final", "trace": "B2-20261217-152059.txt"},
    {"id": "hub-B3", "platform": "hub", "gpu": "Tesla V100-SXM2-32GB", "track": "B3", "version": "v1.2.1",
     "src": "results-final", "trace": "B3-20261217-155957.txt"},
]
RUN_FILES = ("config.json", "job.json", "result.json", "scores_val.json", "train.log", "train_meta.json")


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


def show(ref, path):
    return git("show", f"{ref}:{path}")


def ls(ref, path):
    return [p for p in git("ls-tree", "-r", "--name-only", ref, "--", path).splitlines() if p]


def write(rel, text):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def dump(rel, obj):
    write(rel, json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def jsonl(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def constants(src, names):
    """Module-level constants by name, evaluated from the source (literals only)."""
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def tool_specs(ref):
    """Every tool the LLM roles can call, with its description and arguments, read from the code at ref."""
    lit = next((constants(show(ref, f), {"TOOLS"})["TOOLS"] for f in ls(ref, "src/mh3/literature")
                if f.endswith(".py") and "\nTOOLS = {" in show(ref, f)), None)
    out = [
        {"name": "submit_card", "category": "structured output", "role": "main", "limit": "3 per propose round",
         "description": "Submit the hypothesis card for this try. Code checks it before any run.",
         "schema": "HypothesisCard (card.py)"},
        {"name": "ask_researcher", "category": "delegation", "role": "main", "limit": "2 per propose round",
         "description": "Ask the research assistant one literature question. It searches and reads papers (at most "
                        "4 literature calls per try in total) and returns passage ids with verbatim quotes.",
         "schema": {"question": "str"}},
        {"name": "submit_review", "category": "structured output", "role": "critic", "limit": 2,
         "description": "Submit your review.", "schema": "Critique (card.py)"},
        {"name": "submit_analysis", "category": "structured output", "role": "analyst", "limit": 2,
         "description": "Submit your analysis.", "schema": "Analysis (card.py)"},
    ]
    for name, spec in (lit or {}).items():
        out.append({"name": name, "category": "literature", "role": "researcher", "limit": "4 literature calls per try, shared",
                    "description": spec["description"],
                    "schema": {p: {"type": t, "description": d, "required": p in spec["required"]}
                               for p, (t, d) in spec["params"].items()}})
    return out + NOT_TOOLS


NOT_TOOLS = [  # what code does that no LLM role can call; the same in every version so far
    {"name": "train (not a tool)", "category": "not a tool", "role": "code",
     "description": "runner.run_experiment: 480 s of training on the GPU, then prediction on val. Started by code "
                    "after the critic says go; the agent cannot call or change it."},
    {"name": "keep rule (not a tool)", "category": "not a tool", "role": "code",
     "description": "config.keep_change: keep only if val martensite IoU rises >= KEEP_MIN_IOU_GAIN and fraction MAE "
                    "gets worse by <= KEEP_MAX_FRAC_MAE_WORSE_PP. The reference is B0's mean over seeds."},
    {"name": "verdict (not a tool)", "category": "not a tool", "role": "code",
     "description": "card.verdict: confirmed / refuted / inconclusive for the card's own prediction; inside 2 x B0 std is inconclusive."},
    {"name": "test set (no access)", "category": "not a tool", "role": "nobody",
     "description": "There is no tool that reads the 7 test images. scripts/final_test.py runs once, by a human, after the team's yes."},
]


def build_version(vid, v):
    ref = v["commit"]
    d = f"versions/{vid}"
    files = {
        "src/mh3/agent/loop.py", "src/mh3/agent/models.py", "src/mh3/agent/card.py", "src/mh3/config.py",
        "docs/briefing/briefing.md", "src/mh3/literature/session.py", "src/mh3/literature/settings.py",
        "src/mh3/literature/adapters.py", "src/mh3/agent/trace.py", "src/mh3/runner.py", "src/mh3/train.py",
        "scripts/run_agent.py",
    } | set(ls(ref, "src/mh3/agent/skills"))
    for f in sorted(files):
        try:
            write(f"{d}/source/{f}", show(ref, f))
        except subprocess.CalledProcessError:
            pass
    loop = show(ref, "src/mh3/agent/loop.py")
    lc = constants(loop, {"TRIES", "PROPOSAL_ATTEMPTS", "CRITIC_ROUNDS", "MODEL_CALLS", "RESEARCHER_CALLS",
                          "SKILLS_BY_ROLE"})
    mc = constants(show(ref, "src/mh3/agent/models.py"), {"B2_MODEL", "B3_DEFAULTS", "EFFORT", "PRICES", "LADDER"})
    cc = constants(show(ref, "src/mh3/config.py"), {"SEARCH_SPACE", "B0_CONFIG", "FIXED", "KEEP_MIN_IOU_GAIN",
                                                  "KEEP_MAX_FRAC_MAE_WORSE_PP"})
    briefing = show(ref, "docs/briefing/briefing.md")
    skills = {os.path.basename(f)[:-3]: show(ref, f) for f in ls(ref, "src/mh3/agent/skills")
              if f.endswith(".md") and not f.endswith("README.md")}
    roles = ["main", "researcher", "critic", "analyst"]
    # The system prompt of a role is exactly what loop._agent sends: briefing, then the role's skills, joined by a blank line.
    system = {r: "\n\n".join([briefing, *[skills[s] for s in lc["SKILLS_BY_ROLE"][r] if s in skills]]) for r in roles}
    for r, text in system.items():
        write(f"{d}/prompts/system_{r}.txt", text)
    user_prompts = {  # the per-call user messages, as loop.py builds them; {state} is state_text(...)
        "main": "{state}{previous card + researcher replies, revise round only}{Feedback on your previous card: ..., revise round only}\n\nPlan the next try and submit it with submit_card.",
        "researcher": "Question: {question}\nLiterature calls left this try: {left}.",
        "critic": "{state}\n\nProposed try (author not shown):\n{card as JSON}",
        "analyst": "{state}\n\nThe try's card:\n{card as JSON}\n\nComputed by code:\n{decision, verdict, error pattern as JSON}",
    }
    tools = tool_specs(ref)
    lit_settings = show(ref, "src/mh3/literature/settings.py")
    m = re.search(r"calls_per_try: int = (\d+)", lit_settings)
    cfg = {
        "id": vid, **v, "date": git("show", "-s", "--format=%ad", "--date=iso", ref).strip(),
        "author": git("show", "-s", "--format=%an", ref).strip(),
        "components": {
            "orchestration": {"loop": "v1 (fixed pipeline, run with --loop v1)",
                              "steps": ["propose (main)", "research (researcher, via ask_researcher)",
                                        "critic (go | revise, sees the card, not the author)",
                                        "train (code, 480 s)", "verdict (code)", "analyse (analyst)"],
                              "revise": f"a revise sends the card back {lc['CRITIC_ROUNDS']} time; the revise round gets "
                                        "its previous card and the researcher's replies",
                              "tries": lc["TRIES"], "proposal_attempts": lc["PROPOSAL_ATTEMPTS"],
                              "model_call_limits": lc["MODEL_CALLS"], "researcher_calls_per_round": lc["RESEARCHER_CALLS"],
                              "literature_calls_per_try": int(m.group(1)) if m else None},
            "models": {"B2": {r: mc["B2_MODEL"] for r in roles},
                       "B3": {r: mc["B3_DEFAULTS"][r][0] for r in roles},
                       "B3_why": {r: mc["B3_DEFAULTS"][r][1] for r in roles},
                       "effort": mc["EFFORT"], "escalation_ladder": mc["LADDER"], "prices_usd_per_mtok": mc["PRICES"]},
            "roles": {r: {"skills": lc["SKILLS_BY_ROLE"][r],
                          "tools": [t["name"] for t in tools if t["role"] == r],
                          "sees": {"main": "state (best config, reference scores, noise band, logbook, last analysis)",
                                   "researcher": "only the question and the calls left",
                                   "critic": "state and the card; not who wrote it",
                                   "analyst": "state, the card and the numbers code computed"}[r]} for r in roles},
            "skills": {k: {"chars": len(t), "loaded_by": [r for r in roles if k in lc["SKILLS_BY_ROLE"][r]]}
                       for k, t in skills.items()},
            "tools": tools,
            "system_prompt": {"how": "briefing.md, then the role's skills, joined by a blank line (loop._agent)",
                              "chars": {r: len(t) for r, t in system.items()}},
            "user_prompts": user_prompts,
            "card_schema": "HypothesisCard, Critique, Analysis in source/src/mh3/agent/card.py",
            "judge": {"keep_min_iou_gain": cc["KEEP_MIN_IOU_GAIN"],
                      "keep_max_frac_mae_worse_pp": cc["KEEP_MAX_FRAC_MAE_WORSE_PP"],
                      "reference": "B0 mean over its seeds for try 1, then the best kept try",
                      "noise_band": "2 x B0 std per score; a prediction inside it is inconclusive"},
            "search_space": cc["SEARCH_SPACE"], "b0_config": cc["B0_CONFIG"], "fixed": cc["FIXED"],
        },
    }
    dump(f"{d}/config.json", cfg)
    return cfg, system, skills, briefing


# loop v2 (v3.0.0 on): the files of build_version plus the v2 loop and the modules the v3 plan adds
V2_FILES = {
    "src/mh3/agent/loop_v2.py", "src/mh3/agent/loop.py", "src/mh3/agent/models.py", "src/mh3/agent/card.py",
    "src/mh3/agent/memory.py", "src/mh3/agent/skills_wiring.py", "src/mh3/agent/training_facts.py",
    "src/mh3/agent/field_facts.py", "src/mh3/agent/trace.py", "src/mh3/config.py", "docs/briefing/briefing.md",
    "src/mh3/literature/session.py", "src/mh3/literature/settings.py", "src/mh3/literature/adapters.py",
    "src/mh3/literature/passages.py", "src/mh3/literature/net.py", "src/mh3/runner.py", "src/mh3/train.py",
    "scripts/run_agent.py",
}


def disk(path):
    with open(os.path.join(REPO, path), encoding="utf-8") as fh:
        return fh.read()


def disk_ls(path):
    root = os.path.join(REPO, path)
    return sorted(os.path.relpath(os.path.join(p, f), REPO).replace("\\", "/")
                  for p, ds, fs in os.walk(root) for f in fs if "__pycache__" not in p)


def describe(obj):
    """A middleware or edit object as plain data (no memory addresses), for config.json."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {"type": type(obj).__name__, **{f.name: describe(getattr(obj, f.name)) for f in dataclasses.fields(obj)}}
    if isinstance(obj, (list, tuple, set)):
        return [describe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): describe(x) for k, x in obj.items()}
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return {"type": type(obj).__name__, **({"edits": describe(obj.edits)} if hasattr(obj, "edits") else {})}


def agent_calls(src):
    """Every self._agent(role, tools, user_text, calls) call in the loop source: role -> user message expressions."""
    out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_agent":
            args = dict(zip(("role", "tools", "user_text", "calls"), node.args))
            args.update({k.arg: k.value for k in node.keywords if k.arg})
            role = args["role"].value if isinstance(args.get("role"), ast.Constant) else ast.unparse(args.get("role"))
            if "user_text" in args:
                out.setdefault(role, []).append(ast.unparse(args["user_text"]))
    return out


def build_version_v2(vid, v):
    """A loop v2 version. Everything is read from the code at build time: from the working tree when the version
    has no commit yet, else from a working tree that must equal that commit. The modules are imported (with
    getattr), so the record is right before and after each task of the v3 plan lands."""
    ref = v["commit"]
    paths = ["src/mh3", "docs/briefing", "scripts/run_agent.py"]
    if ref and subprocess.run(["git", "-C", REPO, "diff", "--quiet", ref, "--", *paths]).returncode:
        sys.exit(f"{vid}: the working tree differs from {ref} in {paths}: check out {ref} first")
    sys.dont_write_bytecode = True  # no __pycache__ in the repo
    sys.path.insert(0, os.path.join(REPO, "src"))
    import importlib.util
    lv = importlib.import_module("mh3.agent.loop_v2")
    md = importlib.import_module("mh3.agent.models")
    cf = importlib.import_module("mh3.config")
    cd = importlib.import_module("mh3.agent.card")
    lit_mod = importlib.import_module("mh3.literature")
    d = f"versions/{vid}"
    skills_dir = "src/mh3/agent/skills"
    for f in sorted(V2_FILES | set(disk_ls(skills_dir))):
        if os.path.exists(os.path.join(REPO, f)):
            write(f"{d}/source/{f}", disk(f))
    manifest_path = os.path.join(REPO, skills_dir, "manifest.json")
    manifest = json.loads(disk(f"{skills_dir}/manifest.json")) if os.path.exists(manifest_path) else None
    roles = ["main", "researcher", "critic", "analyst"]
    by_role = (manifest or {}).get("always") or getattr(lv, "SKILLS_BY_ROLE", {})
    by_role = {r: list(by_role.get(r, [])) for r in roles}
    b3_only = list((manifest or {}).get("b3_only", []))
    on_demand = dict((manifest or {}).get("on_demand", {}))
    skills = {os.path.basename(f)[:-3]: disk(f) for f in disk_ls(skills_dir)
              if f.endswith(".md") and not f.endswith("README.md")}
    briefing = disk("docs/briefing/briefing.md")
    # as loop_v2._agent sends it: briefing, then the role's skills, joined by a blank line
    system = {r: "\n\n".join([briefing, *[skills[s] for s in by_role[r] if s in skills]]) for r in roles}
    if b3_only:
        system["main_B3"] = "\n\n".join([system["main"], *[skills[s] for s in b3_only if s in skills]])
    for r, text in system.items():
        write(f"{d}/prompts/system_{r}.txt", text)
    check = None
    try:
        sw = importlib.import_module("mh3.agent.skills_wiring")
        check = sw.check_skills(manifest, os.path.join(REPO, skills_dir)) if manifest else None
    except ImportError:
        pass

    # the main agent's tools, per track, from the loop itself (B3 may have more, e.g. choose_model)
    main_tools, tool_errors = {}, {}
    from mh3.agent.loop import B0_SUMMARY
    with tempfile.TemporaryDirectory() as tmp:
        for track in ("B2", "B3"):
            try:
                lit = lit_mod.LiteratureSession(track, lit_mod.Settings(results_dir=tmp, cache_dir=tmp))
                kw = {"lit": lit, "runner": lambda *a, **k: None, "results_dir": tmp, "summary_path": B0_SUMMARY,
                      "log": lambda *a, **k: None}
                ok = inspect.signature(lv.AgentLoopV2).parameters
                loop = lv.AgentLoopV2(track, **{k: x for k, x in kw.items() if k in ok})
                loop.rows = []
                main_tools[track] = loop._tools()
            except Exception as e:  # recorded and printed: the record says what could not be read
                tool_errors[track] = f"{type(e).__name__}: {e}"
                print(f"warning: {vid} {track}: main tools not read: {tool_errors[track]}")
                main_tools[track] = []
        memory = None
        if importlib.util.find_spec("mh3.agent.memory"):
            mem = importlib.import_module("mh3.agent.memory").TrackMemory
            m = mem.for_track(tmp, "B2") if hasattr(mem, "for_track") else None
            memory = {"class": "TrackMemory (source/src/mh3/agent/memory.py)",
                      "file": os.path.relpath(str(getattr(m, "path", "")), tmp).replace("\\", "/").replace("B2", "<track>")
                      if m is not None and getattr(m, "path", None) else None}

    main_calls = getattr(lv, "MAIN_CALLS", None)
    sub_calls = getattr(lv, "SUB_CALLS", {})
    names = {t.name for t in main_tools["B2"]}
    tools = [{"name": t.name, "category": "main agent tool", "role": "main",
              "track": "B2 and B3" if t.name in names else "B3 only",
              "limit": f"{main_calls} model calls of the main agent per track, shared",
              "description": t.description, "schema": t.args}
             for t in main_tools["B2"] + [t for t in main_tools["B3"] if t.name not in names]]
    loop_src = disk("src/mh3/agent/loop_v2.py")
    calls = agent_calls(loop_src)
    for name, spec in lit_mod.TOOLS.items() if "researcher" in calls else ():  # else the main agent has them
        tools.append({"name": name, "category": "literature", "role": "researcher",
                      "limit": f"{lit_mod.Settings().calls_per_try} literature calls per try, "
                               f"{getattr(lv, 'RESEARCH_PHASE_CALLS', 0)} in the research phase",
                      "description": spec["description"],
                      "schema": {p: {"type": t, "description": dd, "required": p in spec["required"]}
                                 for p, (t, dd) in spec["params"].items()}})
    owner = {"submit_review": "critic", "submit_analysis": "analyst"}
    for name, schema in re.findall(r'name="(submit_\w+)",\s*args_schema=(\w+)', loop_src):
        model = getattr(cd, schema, None)
        tools.append({"name": name, "category": "structured output", "role": owner.get(name, "sub-agent"),
                      "limit": sub_calls.get(owner.get(name)), "description": f"returns a {schema} (card.py)",
                      "schema": model.model_json_schema() if model is not None else schema})
    tools += NOT_TOOLS
    user_prompts = {r: "\n---\n".join(calls.get(r, [])) or "not called in this version" for r in roles}
    m = lambda r, tr: [t["name"] for t in tools if t["role"] == r and t.get("track", "B2 and B3") in ("B2 and B3", tr)]
    cfg = {
        "id": vid, **v,
        "commit": ref or f"working tree on {git('rev-parse', '--short', 'HEAD').strip()} (not committed)",
        "date": git("show", "-s", "--format=%ad", "--date=iso", ref).strip() if ref else time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "author": git("show", "-s", "--format=%an", ref).strip() if ref else "not committed yet",
        "components": {
            "orchestration": {
                "loop": "v2 (one main agent session per track, run with --loop v2)",
                "steps": [*(["research phase (researcher, before try 1, once per track)"]
                            if hasattr(lv.AgentLoopV2, "research_phase") else []),
                          "main agent session: picks its own order with its tools: " + ", ".join(m("main", "B3"))],
                "revise": "a critic revise costs no run, once per try (loop_v2._run)",
                "tries": getattr(lv, "TRIES", None), "proposal_attempts": "no fixed rounds: one main agent session",
                "model_call_limits": {"main": main_calls, **sub_calls},
                "researcher_calls_per_round": "the main agent's call budget",
                "literature_calls_per_try": lit_mod.Settings().calls_per_try,
                "research_phase_calls": getattr(lv, "RESEARCH_PHASE_CALLS", None),
                "main_middleware": describe(getattr(lv, "MAIN_MIDDLEWARE", None)),
                "memory": memory,
            },
            "models": {"B2": {r: md.B2_MODEL for r in roles},
                       "B3": {r: md.B3_DEFAULTS[r][0] for r in roles},
                       "B3_why": {r: md.B3_DEFAULTS[r][1] for r in roles},
                       "B3_choice": "the main agent may change a sub-agent's model (choose_model)"
                                    if "choose_model" in m("main", "B3") else "fixed defaults, escalation after a failure",
                       "effort": md.EFFORT, "escalation_ladder": md.LADDER, "prices_usd_per_mtok": md.PRICES},
            "roles": {r: {"skills": by_role[r] + (b3_only if r == "main" else []),
                          "tools": m(r, "B3"), "sees": user_prompts[r]} for r in roles},
            "skills": {k: {"chars": len(t), "loaded_by": [r for r in roles if k in by_role[r]],
                           "on_demand": on_demand.get(k), "b3_only": k in b3_only} for k, t in skills.items()},
            "skill_manifest": manifest,
            "skill_check_problems": check,
            "tools": tools,
            "tool_read_errors": tool_errors or None,
            "system_prompt": {"how": "briefing.md, then the role's skills from the manifest, joined by a blank line "
                                     "(loop_v2._agent); main_B3 adds the B3-only skills",
                              "chars": {r: len(t) for r, t in system.items()}},
            "user_prompts": user_prompts,
            "card_schema": "HypothesisCard, CardSet, CardReview, Critique, Analysis in source/src/mh3/agent/card.py",
            "card_schemas": {n: getattr(cd, n).model_json_schema() for n in
                             ("HypothesisCard", "CardSet", "CardReview", "Critique", "Analysis") if hasattr(cd, n)},
            "judge": {"keep_min_iou_gain": cf.KEEP_MIN_IOU_GAIN, "keep_max_frac_mae_worse_pp": cf.KEEP_MAX_FRAC_MAE_WORSE_PP,
                      "reference": "B0 mean over its seeds (of the run's own platform) for try 1, then the best kept try",
                      "noise_band": "2 x B0 std per score; a prediction inside it is inconclusive"},
            "search_space": cf.SEARCH_SPACE, "b0_config": cf.B0_CONFIG, "fixed": cf.FIXED,
        },
    }
    dump(f"{d}/config.json", cfg)
    base = v.get("base")
    if base:
        dump(f"{d}/changes-from-{base}.json", CHANGES.get(vid, []))
        write(f"{d}/diff-from-{base}.patch", git("diff", VERSIONS[base]["commit"], *([ref] if ref else []), "--", *paths))
    return cfg, system, skills, briefing


def register(vid):
    """Add or refresh one version in place: versions/<vid>/, its agents in index.json and bundle.js, README.md.
    Runs, other versions and the skill graph are left as they are, so no hub folder or Colab branch is needed."""
    v = VERSIONS[vid]
    vdir = os.path.join(OUT, "versions", vid)
    if os.path.exists(vdir):
        shutil.rmtree(vdir)  # only this version's folder: a rerun leaves no stale file
    cfg, system, skills, briefing = (build_version_v2 if v.get("loop") == "v2" else build_version)(vid, v)
    if cfg["components"].get("tool_read_errors"):
        sys.exit(f"{vid}: the main agent's tools could not be read; index.json and bundle.js are unchanged")
    agents =[{"id": f"{tr}@{vid}", "track": tr, "version": vid, "models": TRACKS[tr],
               "runs": [r["id"] for r in RUNS if r["version"] == vid and r["track"] == tr]} for tr in ("B2", "B3")]
    with open(os.path.join(OUT, "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    index["versions"][vid] = {**v, "commit": cfg["commit"], "dir": f"versions/{vid}"}
    index["agents"] = [a for a in index["agents"] if a["version"] != vid] + agents
    dump("index.json", index)
    with open(os.path.join(OUT, "bundle.js"), encoding="utf-8") as fh:
        head, _, body = fh.read().partition("window.REG=")
    bundle = json.loads(body.rstrip().removesuffix(";"))
    bundle["versions"][vid] = {"config": cfg, "system_prompts": system, "skills": skills, "briefing": briefing}
    bundle["agents"] = [a for a in bundle["agents"] if a["version"] != vid] + agents
    if vid in CHANGES:
        bundle["changes"][vid] = CHANGES[vid]
    with open(os.path.join(OUT, "bundle.js"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(head + "window.REG=")
        json.dump(bundle, fh, ensure_ascii=False, separators=(",", ":"))
        fh.write(";\n")
    shutil.copyfile(os.path.join(HERE, "REGISTRY_README.md"), os.path.join(OUT, "README.md"))
    print(f"registered {vid} in {OUT}")


def merge_trace(path):
    """The tracer streams one line per token. Merge consecutive stream lines of one kind and role into one event."""
    events, train = [], None
    pat = re.compile(r"^(\d\d:\d\d:\d\d) (\w+)\s+(.*)$")
    epoch = re.compile(r"epoch (\d+) steps \d+ loss ([\d.]+)")
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            mm = pat.match(line.rstrip("\n"))
            if not mm:
                if events:  # a payload with a raw newline: belongs to the previous line
                    events[-1]["raw_tail"] = events[-1].get("raw_tail", "") + line
                continue
            t, kind, rest = mm.groups()
            if kind == "train":
                line_ = json.loads(rest).get("line", "")
                e = epoch.search(line_)
                if train is None:
                    train = {"t": t, "kind": "train_progress", "points": [], "lines": 0}
                    events.append(train)
                train["lines"] += 1
                train["t_end"] = t
                if e:
                    train["points"].append([int(e.group(1)), float(e.group(2))])
                continue
            if rest.startswith("["):
                role, text = rest[1:].split("] ", 1)
                text = json.loads(text)
                last = events[-1] if events else None
                if last and last["kind"] == kind and last.get("role") == role and "text" in last:
                    last["text"] += text
                    last["t_end"] = t
                else:
                    events.append({"t": t, "kind": kind, "role": role, "text": text})
            else:
                train = None if kind == "train_end" else train
                try:
                    events.append({"t": t, "kind": kind, **json.loads(rest)})
                except json.JSONDecodeError:
                    events.append({"t": t, "kind": kind, "raw": rest})
    return events


def colab_file(src, rel):
    try:
        return show(COLAB_BRANCH, f"{src}/{rel}")
    except subprocess.CalledProcessError:
        return None


def build_run(run, hub):
    d = f"runs/{run['id']}"
    track = run["track"]
    if run["platform"] == "hub":
        base = os.path.join(hub, "results-final")
        read = lambda rel: open(os.path.join(base, rel), encoding="utf-8").read() if os.path.exists(os.path.join(base, rel)) else None
        run_dirs = sorted(x for x in os.listdir(os.path.join(base, "runs")) if x.startswith(track + "-"))
    else:
        read = lambda rel: colab_file(run["src"], rel)
        run_dirs = sorted({p.split("/")[3] for p in ls(COLAB_BRANCH, f"{run['src']}/runs") if p.split("/")[3].startswith(track + "-")})
    logbook = read(f"logbook/{track}.jsonl")
    rows = jsonl(logbook) if logbook else []
    write(f"{d}/logbook.jsonl", logbook or "")
    for name in (f"{track}.jsonl", f"{track}_evidence.jsonl"):
        txt = read(f"literature/{name}")
        if txt is not None:
            write(f"{d}/literature/{name}", txt)
    for rd in run_dirs:
        for f in RUN_FILES:
            txt = read(f"runs/{rd}/{f}")
            if txt is not None:
                write(f"{d}/train_runs/{rd}/{f}", txt)
    events = None
    if run.get("trace"):
        tp = os.path.join(hub, "results-final", "agent_traces", run["trace"])
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
        shutil.copyfile(tp, os.path.join(OUT, d, "trace_raw.txt"))
        events = merge_trace(tp)
        write(f"{d}/events.jsonl", "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events))
    tries = [{"try": r.get("try"), "seed": r.get("seed"), "change": r.get("change"), "decision": r.get("decision"),
              "reason": r.get("decision_reason"), "iou_martensite": (r.get("val") or {}).get("iou_martensite"),
              "frac_mae_pp": (r.get("val") or {}).get("frac_mae_pp"), "verdict": (r.get("verdict") or {}).get("verdict"),
              "quotes": len(r.get("citations") or []), "critic": [c and c.get("verdict") for c in r.get("critique") or []],
              "rejected_cards": len(r.get("rejected_cards") or []), "cost_usd": (r.get("llm") or {}).get("cost_usd"),
              "run_id": r.get("run_id"), "time": r.get("time")} for r in rows]
    meta = {**{k: v for k, v in run.items() if k != "src"},
            "commit": VERSIONS[run["version"]]["commit"] if run["version"] else None,
            "source": f"{COLAB_BRANCH}:{run['src']}" if run["platform"] == "colab" else f"hub ~/results-final ({hub})",
            "has_trace": bool(events), "tries": tries,
            "cost_usd": round(sum(t["cost_usd"] or 0 for t in tries), 3),
            "files": sorted(os.path.relpath(os.path.join(p, f), os.path.join(OUT, d)).replace("\\", "/")
                            for p, _, fs in os.walk(os.path.join(OUT, d)) for f in fs)}
    dump(f"{d}/meta.json", meta)
    return meta, rows, events


def skill_graph(versions_skills):
    """Used skills (by role, per version) and Nick's T7 library (PR #46), with replaces / adds / clashes edges."""
    nodes, edges = {}, []
    for vid, (skills, by_role) in versions_skills.items():
        for s, text in skills.items():
            nodes.setdefault(s, {"id": s, "group": "used", "chars": len(text), "versions": []})["versions"].append(vid)
        for role, ss in by_role.items():
            for s in ss:
                edges.append({"from": f"role:{role}", "to": s, "type": "loads", "version": vid})
    readme = show(LIBRARY_BRANCH, "docs/t7-method/README.md")
    texts = {}
    for f in ls(LIBRARY_BRANCH, "docs/t7-method/skills"):
        key = f.split("docs/t7-method/skills/")[1][:-3]
        texts[key] = show(LIBRARY_BRANCH, f)
    for line in readme.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 6 and "/" in cells[0] and not cells[0].startswith("["):
            key, role, rel, use, words, verdict = cells
            nodes[f"lib:{key}"] = {"id": f"lib:{key}", "group": "library", "folder": key.split("/")[0], "role": role,
                                   "use_when": use, "words": int(words) if words.isdigit() else None,
                                   "review_verdict": verdict, "relation": rel, "ran": False}
            mr = re.search(r"replaces (?:your )?(\w[\w-]*)", rel)
            if mr:
                edges.append({"from": f"lib:{key}", "to": mr.group(1), "type": "replaces"})
            mc = re.search(r"clashes with ([\w-]+)", rel)
            if mc:
                other = next((k for k in nodes if k.endswith("/" + mc.group(1))), None)
                if other:
                    edges.append({"from": f"lib:{key}", "to": other, "type": "clashes"})
            if rel.startswith("adds"):
                edges.append({"from": f"lib:{key}", "to": f"role:{role}", "type": "adds"})
    for key, text in texts.items():  # a skill text that names another library skill
        for other in texts:
            if other != key and re.search(rf"`{re.escape(other.split('/')[-1])}`|{re.escape(other.split('/')[-1])}\.md", text):
                edges.append({"from": f"lib:{key}", "to": f"lib:{other}", "type": "mentions"})
    for k, n in nodes.items():
        if k.startswith("lib:"):
            n["text"] = texts.get(k[4:], "")
    return {"source": f"{LIBRARY_BRANCH}:docs/t7-method (PR #46, written for loop v2, never run)",
            "nodes": list(nodes.values()), "edges": edges}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default=os.path.join(os.path.dirname(REPO), "hub-results-17-dec"))
    ap.add_argument("--register", metavar="VERSION", choices=list(VERSIONS),
                    help="add or refresh only this version, in place (e.g. v3.0.0); needs no hub folder")
    args = ap.parse_args()
    if args.register:
        return register(args.register)
    hub = os.path.abspath(args.hub)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    bundle = {"versions": {}, "agents": [], "runs": {}, "changes": CHANGES}
    vs = {}
    for vid, v in VERSIONS.items():
        cfg, system, skills, briefing = (build_version_v2 if v.get("loop") == "v2" else build_version)(vid, v)
        bundle["versions"][vid] = {"config": cfg, "system_prompts": system, "skills": skills, "briefing": briefing}
        if vid not in PENDING:  # the skill graph shows skills that ran
            vs[vid] = (skills, {r: x["skills"] for r, x in cfg["components"]["roles"].items()})
    bundle["patch"] = git("diff", VERSIONS["v1.2.0"]["commit"], VERSIONS["v1.2.1"]["commit"], "--", "src/mh3", "docs/briefing")
    write("versions/v1.2.1/diff-from-v1.2.0.patch", bundle["patch"])
    dump("versions/v1.2.1/changes-from-v1.2.0.json", CHANGES["v1.2.1"])
    for run in RUNS:
        meta, rows, events = build_run(run, hub)
        bundle["runs"][run["id"]] = {"meta": meta, "logbook": rows, "events": events}
    for vid in VERSIONS:
        for track in ("B2", "B3"):
            bundle["agents"].append({"id": f"{track}@{vid}", "track": track, "version": vid, "models": TRACKS[track],
                                     "runs": [r["id"] for r in RUNS if r["version"] == vid and r["track"] == track]})
    # hub extras: the process log, the B0 summary and the dry-val table
    for f in ("agents.log",):
        shutil.copyfile(os.path.join(hub, f), os.path.join(OUT, "runs", "hub-extras-" + f))
    for f in ("b0_summary.json", "dryrun_val_B0.json", "dryrun_val_B2.json", "dryrun_val_B3.json", "dryrun_val_results.md"):
        shutil.copyfile(os.path.join(hub, "results-final", f), os.path.join(OUT, "runs", "hub-extras-" + f))
    for f in ("dryrun_val_B0.json", "dryrun_val_B2.json", "dryrun_val_B3.json", "dryrun_val_results.md"):
        txt = colab_file("results/colab_l4", f)
        if txt:
            write(f"runs/colab-extras-{f}", txt)
    bundle["extras"] = {"hub_dryval": open(os.path.join(hub, "results-final", "dryrun_val_results.md"), encoding="utf-8").read(),
                        "colab_dryval": colab_file("results/colab_l4", "dryrun_val_results.md"),
                        "hub_agents_log": open(os.path.join(hub, "agents.log"), encoding="utf-8").read(),
                        "colab_notes": show(COLAB_BRANCH, "docs/review-17-dec/colab-results.md")}
    # self-check: the skills rebuilt from git match the sizes the hub trace logged, and every try has a logbook row
    for rid, run in bundle["runs"].items():
        for e in run["events"] or []:
            if e["kind"] == "skill":
                got = len(bundle["versions"][run["meta"]["version"]]["skills"][e["skill"]])
                assert got == e["chars"], f"{rid}: skill {e['skill']} is {got} chars in git, {e['chars']} in the trace"
        if run["events"]:
            assert sum(e["kind"] == "try_start" for e in run["events"]) == len(run["logbook"]), rid
    sg = skill_graph(vs)
    dump("skill-graph.json", sg)
    bundle["skill_graph"] = sg
    index = {"built_from": {"repo_head": git("rev-parse", "--short", "HEAD").strip(), "hub_folder": hub,
                            "colab_branch": COLAB_BRANCH, "library_branch": LIBRARY_BRANCH},
             "versions": {k: {**v, "commit": bundle["versions"][k]["config"]["commit"], "dir": f"versions/{k}"}
                          for k, v in VERSIONS.items()},
             "agents": bundle["agents"],
             "runs": [{k: bundle["runs"][r["id"]]["meta"][k] for k in ("id", "platform", "gpu", "track", "version",
                                                                         "commit", "has_trace", "cost_usd")}
                      | {"dir": f"runs/{r['id']}"} for r in RUNS],
             "not_versions": {"v0.1 skeleton, v1.0 LangChain loop": "never ran with an API key on the real data",
                              "v1.1 (PR #47)": "22 dry runs only",
                              "v2.0 free single agent (8d31986, 4283c3a)": "0 runs with an API key"}}
    dump("index.json", index)
    with open(os.path.join(OUT, "bundle.js"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("// generated by harness/build.py from the files in this folder; do not edit\nwindow.REG=")
        json.dump(bundle, fh, ensure_ascii=False, separators=(",", ":"))
        fh.write(";\n")
    shutil.copyfile(os.path.join(HERE, "REGISTRY_README.md"), os.path.join(OUT, "README.md"))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
