"""Skill factory (Challenge 3.13): an LLM writes a microscope skill, the twin tests it, the LLM repairs it, repeat.

    python factory/factory.py --tasks tem_autofocus --out generated_skills

Loop per task:
  1. the LLM writes a skill file (format, allowed calls and the example skill are in the prompt);
  2. a static check rejects forbidden code (twin.* calls, LLM / network imports);
  3. the skill runs on the TRAIN seeds, each in its own process with a timeout;
  4. the results (errors, printed output, the twin's ground-truth check) go back to the LLM, which repairs the skill;
  5. when it passes every train seed, it runs on held-out VALIDATION seeds. Passing those freezes the skill.
The best version so far is always kept. A log (LLM calls, tokens, twin time) is written to factory_log.json.

Ground truth is only seen by the factory and the LLM while learning; the delivered skills never use it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY_FILE = Path.home() / ".anthropic_key"         # the API key, kept outside the repo (never commit a key)
sys.path.insert(0, str(HERE))
from paths import MLM3 as ROOT, OUT  # noqa: E402  (ROOT = the copied MLM3_Challenges bench)
TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]

FORBIDDEN = [
    (r"[\"']twin\.", "twin.* calls are twin-only (not available on a real microscope)"),
    (r"\bimport\s+(anthropic|openai|requests|socket|urllib|http)\b|\bfrom\s+(anthropic|openai|requests|socket|urllib|http)\b",
     "no LLM or network libraries in a skill"),
    (r"\bconfiguration\b", "the server configuration object is the twin's back door; skills must not use it"),
    (r"\bmlm3\b|\btem_twin3\b|\bemtwin\b", "skills must not import the bench or the twin"),
    (r"\bauto_functions\b|\brun_\w*centering\b|\brun_\w*autofocus\b",
     "no microscope auto functions: the skill must do the procedure itself, from images"),
]


# ---------------------------------------------------------------- prompt
def sha(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


GUIDES_DIR = HERE / "guides"                      # the guides the factory pastes into Claude's instructions
LESSONS = GUIDES_DIR / "lessons.md"
GUIDES = [("write-microscope-skill", "format, rules, score, template"),
          ("autoscript-api", "verified API calls and gotchas"),
          ("write-experiment", "how to design an experiment (probe mode)"),
          ("lessons", "what earlier runs learned")]


def system_prompt() -> str:
    """The instructions for the LLM: the job, the guides (read fresh from disk, so new lessons are included) and the
    challenge README. The guides are plain text here: the API has no Skill tool, so the factory pastes them in."""
    readme = (ROOT / "skill_factory" / "README.md").read_text(encoding="utf-8")
    guides = "\n\n".join(f"=== Guide `{name}` ({what}) ===\n{(GUIDES_DIR / f'{name}.md').read_text(encoding='utf-8').strip()}"
                         for name, what in GUIDES)
    return f"""You write microscope "skills": single Python files that perform one procedure on a TEM through the
vendor AutoScript API, without any LLM. Your skills are tested on a digital twin of the microscope.

Follow the guides below: `write-microscope-skill` (format, rules, score, template), `autoscript-api` (verified API
calls and gotchas), `write-experiment` (only for probe mode) and `lessons` (what earlier runs learned; trust lessons
marked CONFIRMED). You cannot run code or reach the microscope from here: the factory runs your code and reports back.

ANSWER FORMAT: think as needed, then give the complete skill file in ONE ```python code block. Nothing after it.

{guides}

=== Challenge README (tasks, their start state, parameters and success criteria) ===
{readme}"""


PICTURE_BYTES_PER_TASK = 12_000_000                # pictures shown to Claude per task (see Factory.pictures)
PICTURES_PER_MESSAGE = 8                           # --pictures
PLANS_DIR = HERE / "plans"
USE_PLANS = True                                  # --no-plans switches the experiment plans off


def plan(task: str) -> str:
    """People's experiment plan for a task: factory/plans/<task>.md (optional): the task in plain
    words, a suggested method and experiments worth doing; no measured results."""
    f = PLANS_DIR / f"{task}.md"
    if not USE_PLANS or not f.exists():
        return ""
    return f.read_text(encoding="utf-8").strip()


def key_lessons(task: str) -> str:
    """The CONFIRMED lessons for this task and for any task, taken out of the lessons guide so they stand right
    next to the job (in the long instructions they were overlooked once: a skill kept the beam dark although a
    lesson said to raise the intensity). Sections are '## For any task', '## <task>' or '## <task>, <date>, <tag>'."""
    out, keep, item = [], False, None
    for line in LESSONS.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            name = line[3:].split(",")[0].strip()
            keep = name in ("For any task", task)
            item = None
            continue
        if not keep:
            continue
        if line.startswith("- "):
            item = line if line.startswith("- CONFIRMED") else None
            if item:
                out.append(item)
        elif item and line.startswith("  ") and line.strip():
            out[-1] += " " + line.strip()       # continuation of the same lesson
        else:
            item = None
    return "\n".join(out)


def first_message(task: str, probes: int = 0) -> str:
    msg = (f"Write the skill for the task `{task}`. Set SKILL['task'] = '{task}'. Read the task's start state, "
           f"parameters and success criterion in the table above.")
    lessons = key_lessons(task)
    if lessons:
        msg += ("\n\nKEY LESSONS for this task, CONFIRMED by earlier runs (follow them unless your own experiment "
                f"shows otherwise; check your skill against each of them before you answer):\n{lessons}")
    if os.environ.get("FACTORY_START") == "jury" and task in ("find_particles", "raster_count"):
        msg += ("\n\nHOW YOUR TESTS START (this run): as in the jury's bench, right after the C2 aperture task. "
                "Before this task only the C2 skill has run; the C2 task's setup rolls a new eucentric-height error "
                "that nothing fixes, so the sample is usually far from its eucentric height (often tens of µm) and "
                "out of focus, and the focus knob is wherever the earlier program left it. The same holds in your "
                "experiments. The skill must check and fix height and focus itself before it relies on any picture.")
    p = plan(task)
    if p:
        msg += ("\n\nEXPERIMENT PLAN from people who know microscopy (a suggested method and experiments worth doing; "
                f"run them and decide from your own results):\n{p}")
    if probes:
        msg += f"""

PROBE MODE: before writing the skill you may run up to {probes} EXPERIMENT(S) on the twin, to measure the facts you
need (noise, which settings give a usable signal, directions and sizes of effects). Follow the `write-experiment`
guide. An experiment is ONE ```python block that defines
`def experiment(microscope, truth, params):` (truth() returns the twin's hidden state; only experiments get it).
The factory sets the twin up as for this task, runs it and sends you everything it printed, and SHOWS you some of the
camera pictures it took (with their settings); the same after each skill test. You choose which ones: print a line
`SHOW: 2, 5` (picture numbers in the order taken, 1 = first, counted per seed; at most {PICTURES_PER_MESSAGE} per
message, most of them from the first seed); without it you get pictures spread over the run. Earlier tasks failed
for a long time because nobody measured such facts first; use your experiments, but stop as soon as you know enough.
Before you rely on a lesson that gives a NUMBER (a setting such as an intensity, or a precision claim such as "this
magnification is enough"), check that number with one short experiment: numbers are what change between seeds and
setups. Lessons about API calls and rules need no check.
Each answer is either an experiment or the complete skill (one ```python block, nothing after it). Before each new
answer, write what you learned so far as lines starting with 'FACT: '. While repairing the skill later you may
again answer with an experiment, as long as some are left."""
    return msg


def is_experiment(code: str) -> bool:
    return bool(re.search(r"^def experiment\(", code, re.M)) and not re.search(r"^def run\(", code, re.M)


def experiment_feedback(results: list[dict], left: int) -> str:
    lines = ["Experiment results:"]
    for r in results:
        lines.append(f"--- seed {r['seed']} ({r.get('seconds')} s), task params {json.dumps(r.get('params'))}")
        if r.get("error"):
            lines.append("error:\n" + r["error"][-2000:])
        out = r.get("stdout") or "(nothing printed)"
        lines.append(out if len(out) <= 6000 else out[:3000] + "\n[... middle left out ...]\n" + out[-3000:])
    lines.append(f"Write what you learned as 'FACT: ' lines. Then give ONE ```python block: "
                 + (f"another experiment ({left} left) or the complete skill." if left else
                    "the complete skill (no experiments left)."))
    return "\n".join(lines)


def feedback_message(results: list[dict], stage: str, show_truth: bool) -> str:
    lines = [f"Results on {stage} seeds:"]
    for r in results:
        d = {"seed": r["seed"], "ok": r["ok"], "seconds": r["seconds"], "params": r.get("params")}
        if show_truth:
            d["check (ground truth, NOT available to the skill)"] = r.get("check")
        lines.append(json.dumps(d, default=float))
        if r.get("error"):
            lines.append("error:\n" + r["error"][-2500:])
        if r.get("stdout"):
            out = r["stdout"]
            if len(out) <= 5000:
                lines.append("printed output (complete):\n" + out)
            else:   # the start (setup, calibration) matters as much as the end
                lines.append(f"printed output (first 2500 and last 2500 of {len(out)} characters):\n"
                             + out[:2500] + "\n[... middle left out ...]\n" + out[-2500:])
    lines.append("Repair or improve the skill and give the complete file again.")
    return "\n".join(lines)


# ---------------------------------------------------------------- factory
class Factory:
    def __init__(self, args):
        self.a = args
        # the key: from the terminal (ANTHROPIC_API_KEY) or else from ~/.anthropic_key, a file OUTSIDE the repo
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key and KEY_FILE.exists():
            key = KEY_FILE.read_text(encoding="utf-8-sig").strip()
        if not key:
            sys.exit(f"No API key: put it in {KEY_FILE} (one line) or set ANTHROPIC_API_KEY in this terminal.")
        import anthropic                         # only the factory talks to Claude; skills never import it
        self.client = anthropic.Anthropic(api_key=key, timeout=args.llm_timeout)
        self.system = system_prompt()
        self.log = {"model": args.model, "tasks": {}}
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.work = self.out / "_attempts"
        self.work.mkdir(exist_ok=True)
        sf = self.out / "factory_state.json"
        self.state = json.loads(sf.read_text()) if sf.exists() else {}
        self.picked = {}                               # "session" -> the shared practice seeds (--auto-seeds)

    def train_seeds(self, task):
        return self.picked.get("session", self.a.train_seeds)

    # ---- practice seeds chosen automatically (seedpick.py), no LLM
    def pick_seeds(self, task="session"):
        """ONCE, before the first task: scan --auto-seeds seeds (one seed = one session: the start values of every
        task) and pick one shared set that covers the extremes of all tasks (+ earlier hard cases). Every task is
        then practised on the same sessions, in real-world order."""
        a = self.a
        scan = range(a.scan_first, a.scan_first + a.auto_seeds)
        overlap = sorted(set(a.val_seeds) & set(scan))
        if overlap:
            print(f"  WARNING: validation seeds {overlap} are inside the scanned range; keep them apart (e.g. 1000+)")
        print(f"  picking practice seeds: scanning seeds {scan.start}-{scan.stop - 1} (no LLM) ...")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "picks.json"
            t0 = time.time()
            p = subprocess.run([sys.executable, str(HERE / "seedpick.py"), task, "--first", str(scan.start),
                                "--count", str(a.auto_seeds), "--max", str(a.max_train), "--port", str(a.port),
                                "--out", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=60 * 60)
            secs = time.time() - t0
            if not out.exists():
                print("  seed pick FAILED, keeping --train-seeds:\n" + (p.stderr or p.stdout)[-1500:])
                return self.a.train_seeds
            res = json.loads(out.read_text(encoding="utf-8"))
        (self.work / f"seedpick_{task}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        for line in p.stdout.splitlines()[-(len(res["seeds"]) + 1):]:
            print("  " + line.strip())
        self.log.setdefault("seed_pick", {})[task] = {"seeds": res["seeds"], "reasons": res["reasons"],
                                                      "twin_seconds": round(secs, 1)}
        self.picked[task] = res["seeds"]
        return res["seeds"]

    # ---- LLM
    def ask(self, messages, stats, want_code=True, either=False) -> str:
        """Send the conversation of this task to Claude (Anthropic API, key in ANTHROPIC_API_KEY).

        Returns the skill code (want_code) or the plain answer text. The API remembers nothing, so every call sends
        the whole conversation (`messages`); prompt caching makes the repeated part cheap. Claude's answer is kept
        complete (its thinking too, under "blocks") and sent back unchanged on the next call."""
        if want_code:
            tail = ("End with ONE ```python block: an experiment or the complete skill." if either else
                    "End with the complete skill in one ```python block.")
            messages[-1] = {**messages[-1], "content": messages[-1]["content"] + f"\n\n({tail})"}
        api_messages = [{"role": m["role"], "content": m.get("blocks") or self.with_pictures(m)} for m in messages]
        import anthropic
        for attempt in range(1, 11):
            try:
                with self.client.beta.messages.stream(
                        model=self.a.model, max_tokens=64000, system=self.system, messages=api_messages,
                        output_config={"effort": self.a.effort},   # Opus 5.5 always thinks; effort sets how much
                        cache_control={"type": "ephemeral"},       # repeated conversation is read from the cache
                        betas=["server-side-fallback-2026-07-01"],
                        fallbacks="default",                       # if the model declines, another one answers
                ) as stream:
                    resp = stream.get_final_message()
                break
            except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
                # a dropped internet connection once ended a whole run (2026-12-16): wait and try again
                if attempt == 10:
                    raise
                print(f"  (Claude not reachable: {type(e).__name__}; trying again in 30 s, {attempt}/10)")
                time.sleep(30)
        stats["llm_calls"] += 1
        u = resp.usage
        stats["input_tokens"] += (u.input_tokens or 0) + (u.cache_read_input_tokens or 0) \
            + (u.cache_creation_input_tokens or 0)
        stats["cached_input_tokens"] = stats.get("cached_input_tokens", 0) + (u.cache_read_input_tokens or 0)
        stats["output_tokens"] += u.output_tokens or 0
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined the request: {resp.stop_details}")
        text = "".join(b.text for b in resp.content if b.type == "text")
        if resp.stop_reason == "max_tokens":
            print("  (warning: Claude's answer was cut off at max_tokens)")
        messages.append({"role": "assistant", "content": text, "blocks": [b.to_dict() for b in resp.content]})
        if not want_code:
            return text
        blocks = re.findall(r"```python\s*\n(.*?)```", text, re.S)
        return blocks[-1] if blocks else ""

    # ---- pictures: Claude SEES some of the pictures each experiment / test took (recorded by recorder.py)
    @staticmethod
    def with_pictures(m: dict):
        """A user message as API content: its text, then each picture with its label (text block + image block)."""
        if not m.get("images"):
            return m["content"]
        import base64
        out = [{"type": "text", "text": m["content"]}]
        for label, png in m["images"]:
            out.append({"type": "text", "text": label})
            out.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                     "data": base64.b64encode(png).decode("ascii")}})
        return out

    def pictures(self, runs: list[tuple[str, int]], seeds_first: list[int] | None = None) -> list[tuple[str, bytes]]:
        """Pick up to --pictures recorded pictures of these runs (program stem, seed); the first run gets most. The
        program chooses them by printing `SHOW: 2, 5` (picture numbers in the order taken, 1 = first); without such a
        line they are spread from the first to the last picture. Returns (label, PNG bytes) pairs."""
        from recorder import describe, frame_png
        budget = self.a.pictures
        if budget <= 0:
            return []
        # The API resends the whole conversation on every call, pictures included (request limit 32 MB): stop adding
        # pictures to a task's conversation after PICTURE_BYTES_PER_TASK (about 45 pictures of 512 px).
        if getattr(self, "pic_bytes", 0) >= PICTURE_BYTES_PER_TASK:
            return []
        if seeds_first:                            # e.g. failing seeds first
            runs = sorted(runs, key=lambda r: r[1] not in seeds_first)
        runs = runs[:2]
        shares = [budget] if len(runs) == 1 else [budget - budget // 4, budget // 4]
        out, sent = [], {}
        for (stem, seed), share in zip(runs, shares):
            tl = self.work / "frames" / f"{stem}_seed{seed}" / "timeline.json"
            if not tl.exists():
                continue
            pics = [e for e in json.loads(tl.read_text(encoding="utf-8"))["events"] if e["kind"] == "picture"]
            if not pics:
                continue
            chosen = self.shown_by_program(stem, seed, len(pics))
            idx = chosen[:share] if chosen else \
                sorted({round(i * (len(pics) - 1) / max(share - 1, 1)) for i in range(min(share, len(pics)))})
            if chosen and len(chosen) > share:
                print(f"    SHOW asked for {len(chosen)} pictures on seed {seed}; {share} shown")
            for i in idx:
                e = pics[i]
                try:
                    png = frame_png(tl.parent / e["frame"])
                except Exception:
                    continue
                if getattr(self, "pic_bytes", 0) + len(png) > PICTURE_BYTES_PER_TASK:
                    print("  (picture limit of this task reached: no more pictures sent to Claude)")
                    self.pic_bytes = PICTURE_BYTES_PER_TASK          # full: later messages get none
                    break
                self.pic_bytes = getattr(self, "pic_bytes", 0) + len(png)
                label = (f"Picture {i + 1} of {len(pics)} taken on seed {seed} (at {e['t']:.1f} s into the run): "
                         f"{describe(e)}. Shown contrast-stretched (1st-99th percentile of this picture), so "
                         f"brightness is not comparable between pictures: use the numbers for that.")
                out.append((label, png))
                sent.setdefault(tl.parent, []).append({"frame": e["frame"], "label": label,
                                                       "chosen_by_program": bool(chosen)})
        for folder, items in sent.items():      # for the viewer: which pictures Claude saw, with the same labels
            (folder / "shown_to_claude.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
        return out

    def shown_by_program(self, stem: str, seed: int, n: int) -> list[int]:
        """Picture numbers the program asked for with `SHOW: 2, 5` lines in its printout (0-based, valid, in order)."""
        log = self.work / "logs" / f"{stem}_seed{seed}.json"
        try:
            out = json.loads(log.read_text(encoding="utf-8")).get("stdout") or ""
        except Exception:
            return []
        picked = []
        for line in re.findall(r"^\s*SHOW:\s*([\d,\s]+)$", out, re.M | re.I):
            for k in re.findall(r"\d+", line):
                i = int(k) - 1
                if 0 <= i < n and i not in picked:
                    picked.append(i)
        return picked

    def pictures_note(self, pics) -> str:
        if pics:
            return (f"\n\nBelow you SEE {len(pics)} of the pictures it took, each with its settings. Look at them "
                    "before trusting your numbers: what is visible (particles, film texture, holes, a dark or empty "
                    "field)?")
        if self.a.pictures > 0 and getattr(self, "pic_bytes", 0) >= PICTURE_BYTES_PER_TASK:
            return "\n\n(No pictures this time: the size limit for pictures in this conversation is reached.)"
        return ""

    # ---- tests
    @staticmethod
    def static_check(code: str, task: str) -> list[str]:
        problems = [why for pat, why in FORBIDDEN if re.search(pat, code)]
        if "def run(" not in code:
            problems.append("no `def run(microscope, **params)`")
        if "SKILL" not in code or task not in code:
            problems.append(f"SKILL dict missing or its task is not '{task}'")
        try:
            compile(code, "skill.py", "exec")
        except SyntaxError as e:
            problems.append(f"syntax error: {e}")
        return problems

    def run_seeds(self, skill_file: Path, task: str, seeds, stats) -> list[dict]:
        results = []
        for seed in seeds:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "r.json"
                t0 = time.time()
                cmd = [sys.executable, str(HERE / "runner.py"), str(skill_file), task, str(seed), str(out),
                       "--port", str(self.a.port),
                       # steps + pictures for the viewer and for Claude: _attempts/frames/<skill>_seed<n>/
                       "--record", str(self.work / "frames" / f"{skill_file.stem}_seed{seed}")]
                try:
                    p = subprocess.run(cmd, cwd=ROOT, timeout=self.a.timeout, capture_output=True, text=True)
                    r = json.loads(out.read_text()) if out.exists() else {
                        "seed": seed, "ok": False, "seconds": None,
                        "error": "runner produced no result:\n" + (p.stderr or p.stdout)[-2500:]}
                except subprocess.TimeoutExpired:
                    r = {"seed": seed, "ok": False, "seconds": self.a.timeout,
                         "error": f"TIMEOUT: the skill ran longer than {self.a.timeout} s and was killed"}
                stats["twin_seconds"] += time.time() - t0
            # keep every run (printout included) so a human can read it later: _attempts/logs/<skill>_seed<n>.json
            logs = self.work / "logs"
            logs.mkdir(exist_ok=True)
            (logs / f"{skill_file.stem}_seed{seed}.json").write_text(
                json.dumps(r, default=float, indent=1), encoding="utf-8")
            if r.get("setup_failed"):
                r["error"] = ((r.get("error") or "") + "\nNOT COUNTED: an earlier setup step failed on this seed ("
                              + ", ".join(r["setup_failed"]) + "), so the task started from a bad state.").strip()
            print(f"    seed {seed}: {'ok  ' if r['ok'] else 'FAIL'} {r.get('seconds')} s {json.dumps(r.get('check', {}), default=float)}"
                  + (f"  [setup failed: {', '.join(r['setup_failed'])}; not counted]" if r.get("setup_failed") else ""))
            if r.get("error"):
                print("      error: " + r["error"].strip().splitlines()[-1][:300])
            results.append(r)
        return results

    @staticmethod
    def counted(results) -> list[dict]:
        """The runs that count: not those where an earlier setup step of the chain failed (bad start state)."""
        return [r for r in results if not r.get("setup_failed")]

    @staticmethod
    def score(results) -> float:
        if not results:
            return 0.0
        rate = sum(r["ok"] for r in results) / len(results)
        t = sum((r.get("seconds") or 0) for r in results) / len(results)
        return rate / (1 + t / 300)

    # ---- main loop for one task
    def make(self, task: str):
        print(f"\n=== {task} ===" + ("  (with experiment plan)" if plan(task) else ""))
        self.system = system_prompt()            # fresh: includes lessons written by earlier tasks of this run
        stats = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "twin_seconds": 0.0, "attempts": []}
        self.log["tasks"][task] = stats
        self.pic_bytes = 0                       # pictures shown to Claude in this task's conversation (bytes)
        probes_left = self.a.probe
        stats["experiments"] = []
        messages = [{"role": "user", "content": first_message(task, probes_left)}]
        best = (-1.0, None)
        status = "not solved"
        # A solved skill (e.g. with --redo) stays in place until a new version is solved too: unsolved attempts
        # never overwrite it (a failed --redo run once replaced a working skill with a failed attempt).
        keep_solved = self.is_solved(task)
        self.failing = []
        last_runs = []                           # (attempt, "practice"/"exam", results) for the lesson step
        it = 0
        while it < self.a.max_iters:
            code = self.ask(messages, stats, either=self.a.probe > 0)
            self.save_facts(task, messages[-1]["content"], stats)
            if is_experiment(code):
                if probes_left <= 0:
                    it += 1                      # counts as a wasted attempt, so this loop always ends
                    messages.append({"role": "user", "content": "No experiments are left. Give the complete "
                                     "skill now (one ```python block defining run)."})
                    continue
                probes_left -= 1
                text, pics = self.run_experiment(task, code, stats, probes_left)
                messages.append({"role": "user", "content": text + self.pictures_note(pics), "images": pics})
                continue
            it += 1
            f = self.work / f"{task}_v{it}.py"
            f.write_text(code, encoding="utf-8")
            problems = self.static_check(code, task)
            print(f"  attempt {it}: {f.name}" + (f"  rejected: {problems}" if problems else ""))
            if problems:
                stats["attempts"].append({"iter": it, "rejected": problems})
                messages.append({"role": "user", "content": "The file was rejected before running:\n- "
                                 + "\n- ".join(problems) + "\nFix it and give the complete file again."})
                continue
            train = self.run_seeds(f, task, self.train_seeds(task), stats)
            last_runs = [(it, "practice", train)]
            # later experiments run on a seed that just failed (the 2 default seeds may be the easy ones)
            self.failing = [r["seed"] for r in self.counted(train) if not r["ok"]]
            sc = self.score(self.counted(train))
            stats["attempts"].append({"iter": it, "train_score": sc, "train_ok": [r["ok"] for r in train]})
            if sc > best[0]:
                best = (sc, code)
                if not keep_solved:
                    (self.out / f"{task}.py").write_text(code, encoding="utf-8")
            if self.counted(train) and all(r["ok"] for r in self.counted(train)):
                print("  passed all train seeds -> validation")
                val = self.run_seeds(f, task, self.a.val_seeds, stats)
                last_runs.append((it, "exam", val))
                cval = self.counted(val)
                vrate = sum(r["ok"] for r in cval) / len(cval) if cval else 0.0
                stats["attempts"][-1]["val_rate"] = vrate
                if vrate >= self.a.val_threshold:
                    (self.out / f"{task}.py").write_text(code, encoding="utf-8")
                    status = f"solved (validation {vrate:.0%})"
                    break
                # unseen seeds: tell the LLM how it failed, but not the ground truth
                pics = self.pictures([(f.stem, r["seed"]) for r in val], [r["seed"] for r in val if not r["ok"]])
                messages.append({"role": "user", "content": "It passed the train seeds but generalises poorly. "
                                 + feedback_message(val, "unseen validation", show_truth=False)
                                 + self.pictures_note(pics), "images": pics})
            else:
                pics = self.pictures([(f.stem, r["seed"]) for r in train], [r["seed"] for r in train if not r["ok"]])
                messages.append({"role": "user", "content": feedback_message(train, "train", show_truth=True)
                                 + self.pictures_note(pics), "images": pics})
        stats["status"] = status
        stats["best_train_score"] = best[0]
        stats["twin_seconds"] = round(stats["twin_seconds"], 1)
        print(f"  {task}: {status}; {stats['llm_calls']} LLM calls, {stats['twin_seconds']} s of twin time")
        solved = status.startswith("solved")
        if solved:
            self.state[task] = {"status": status, "sha": sha(self.out / f"{task}.py")}
            self.save_state()
        if not self.a.no_lessons and stats["llm_calls"] > 0:
            self.learn(task, messages, stats, solved=solved, runs=last_runs)
        return solved

    # ---- probe mode: experiments written by the LLM, run by the factory (they may read the truth)
    def run_experiment(self, task, code, stats, left) -> str:
        n = len(stats["experiments"]) + 1
        f = self.work / f"{task}_exp{n}.py"
        f.write_text(code, encoding="utf-8")
        problems = [why for pat, why in FORBIDDEN[1:2] if re.search(pat, code)]
        if problems or "def experiment(" not in code:
            problems = problems or ["no `def experiment(microscope, truth, params)`"]
            print(f"  experiment {n}: {f.name}  rejected: {problems}")
            stats["experiments"].append({"n": n, "rejected": problems})
            return ("The experiment was rejected before running:\n- " + "\n- ".join(problems) +
                    f"\nFix it, or write the skill. Experiments left: {left}."), []
        failing = getattr(self, "failing", [])
        seeds = self.a.probe_seeds or (failing[:1] + [s for s in self.train_seeds(task) if s not in failing][:1]
                                       if failing else self.train_seeds(task)[:2])
        print(f"  experiment {n}: {f.name} on seeds {seeds}")
        results = []
        for seed in seeds:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "r.json"
                t0 = time.time()
                try:
                    rec = ["--record", str(self.work / "frames" / f"{f.stem}_seed{seed}")]
                    p = subprocess.run([sys.executable, str(HERE / "probe_runner.py"), str(f), task, str(seed),
                                        str(out), "--port", str(self.a.port)] + rec, cwd=ROOT,
                                       timeout=self.a.probe_timeout, capture_output=True, text=True)
                    r = json.loads(out.read_text()) if out.exists() else {
                        "seed": seed, "seconds": None, "error": "no result:\n" + (p.stderr or p.stdout)[-2000:]}
                except subprocess.TimeoutExpired:
                    r = {"seed": seed, "seconds": self.a.probe_timeout,
                         "error": f"TIMEOUT: the experiment ran longer than {self.a.probe_timeout} s and was killed"}
                stats["twin_seconds"] += time.time() - t0
            logs = self.work / "logs"
            logs.mkdir(exist_ok=True)
            (logs / f"{f.stem}_seed{seed}.json").write_text(json.dumps(r, default=float, indent=1), encoding="utf-8")
            print(f"    seed {seed}: {r.get('seconds')} s" + ("  error: " + r["error"].strip().splitlines()[-1][:200]
                                                            if r.get("error") else ""))
            results.append(r)
        pics = self.pictures([(f.stem, s) for s in seeds])
        stats["experiments"].append({"n": n, "seeds": seeds, "seconds": [r.get("seconds") for r in results],
                                     "pictures_shown": len(pics)})
        return experiment_feedback(results, left), pics

    def save_facts(self, task, text, stats):
        """Keep the LLM's 'FACT:' lines (per task, in _attempts/probe_facts_<task>.md). They become shared lessons
        only through the lessons step, and only CONFIRMED when the skill is solved."""
        facts = [ln.strip()[5:].strip() for ln in text.splitlines() if ln.strip().upper().startswith("FACT:")]
        new = [x for x in facts if x not in stats.setdefault("facts", [])]
        if not new:
            return
        stats["facts"] += new
        with open(self.work / f"probe_facts_{task}.md", "a", encoding="utf-8") as fh:
            fh.write(f"\n## {time.strftime('%Y-%m-%d %H:%M')}\n" + "\n".join(f"- {x}" for x in new) + "\n")
        print(f"  facts: {len(new)} new (" + "; ".join(x[:70] for x in new[:3]) + ("; ..." if len(new) > 3 else "") + ")")

    # ---- skip what is solved
    def is_solved(self, task) -> bool:
        st, f = self.state.get(task), self.out / f"{task}.py"
        return bool(st) and f.exists() and st.get("sha") == sha(f)

    def save_state(self):
        (self.out / "factory_state.json").write_text(json.dumps(self.state, indent=1))

    # ---- lessons: the factory improves itself from task to task
    @staticmethod
    def results_table(runs) -> str:
        """The last attempt's practice and exam results as plain lines (seed, pass/fail, the check values, time).
        Shown to Claude only in the lesson step, when the task is over: a skill that passes at once otherwise
        never shows Claude how close it came."""
        def fmt(v):
            return f"{v:.3g}" if isinstance(v, float) else str(v)
        rows = []
        for it, kind, results in runs:
            for r in results:
                check = ", ".join(f"{k} {fmt(v)}" for k, v in (r.get("check") or {}).items())
                secs = r.get("seconds")
                rows.append(f"  attempt {it} {kind} seed {r.get('seed')}: {'PASS' if r['ok'] else 'FAIL'}; "
                            f"{check or 'no check values'}; {fmt(float(secs)) if secs is not None else '?'} s")
        return "\n".join(rows) or "  (no runs)"

    def learn(self, task, messages, stats, solved: bool, runs=()):
        """Ask Claude (same session, so it has seen every attempt and result) what it learned, and append it to
        the `lessons` guide that every later task gets. Lessons of a task that did not pass are marked
        UNCONFIRMED, so they are leads to check, not facts."""
        tag = "CONFIRMED" if solved else "UNCONFIRMED"
        messages.append({"role": "user", "content": (
            "RESULTS of the last attempt (the check values are the bench's measurement against the true answer; "
            "look at the margins to the pass line, systematic signs such as every result on one side, and times):\n"
            + self.results_table(runs) + "\n\n"
            f"The work on `{task}` is over ({'solved' if solved else 'NOT solved'}). Write the lessons a future skill "
            "writer should know, for any task: facts about the AutoScript API, the twin's behaviour, and methods that "
            "worked or failed. Only what the test results in this conversation showed; no numbers tuned to one seed. "
            "FIRST compare the existing CONFIRMED lessons for this task with this run's results (practice AND exam "
            "seeds). If a result contradicts or weakens one (for example a failed or barely passed exam seed, or a "
            "margin much thinner than the lesson suggests), write a correcting lesson that names the old lesson and "
            "says what is wrong with it, with the evidence. A solved task does not prove every lesson it used. "
            "At most 6 lines, each starting with '- ' and naming its evidence briefly. No code block, no other text. "
            "Do not use any tool.")})
        try:
            text = self.ask(messages, stats, want_code=False)
        except Exception as e:
            print(f"  lessons: skipped ({e})")
            return
        lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("- ")][:6]
        if not lines:
            print("  lessons: none given")
            return
        def label(ln):
            # Claude sometimes starts a line with its own label; don't double it ("CONFIRMED: CONFIRMED"), and keep
            # its own UNCONFIRMED (a lead it did not check) even when the task was solved.
            body = ln[2:].strip()
            own = re.match(r"(UNCONFIRMED|CONFIRMED)\b[:\s-]*", body, re.I)
            t = tag
            if own:
                body = body[own.end():]
                if own.group(1).upper() == "UNCONFIRMED":
                    t = "UNCONFIRMED"
            return f"- {t} (factory, {task}): {body}"
        block = f"\n## {task}, {time.strftime('%Y-%m-%d %H:%M')}, {tag}\n\n" + "\n".join(label(ln) for ln in lines) + "\n"
        with open(LESSONS, "a", encoding="utf-8") as fh:
            fh.write(block)
        stats["lessons"] = lines
        print(f"  lessons: {len(lines)} added to the `lessons` guide ({tag})")

    def save_log(self):
        (self.out / "factory_log.json").write_text(json.dumps(self.log, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=TASKS, choices=TASKS)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--model", default="claude-opus-5-5", help="Claude model (API model id)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                    help="how much Claude thinks per answer (medium since 2026-12-16; the three solved skills were "
                         "made with low)")
    ap.add_argument("--llm-timeout", type=int, default=900, help="seconds to wait for one Claude answer")
    ap.add_argument("--max-iters", type=int, default=6)
    ap.add_argument("--train-seeds", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--val-seeds", type=int, nargs="*", default=[101, 102, 103])
    ap.add_argument("--val-threshold", type=float, default=0.67)
    ap.add_argument("--timeout", type=int, default=1500,
                    help="seconds per run (the earlier setup steps of the chain included) before it is killed")
    ap.add_argument("--port", type=int, default=7524)
    ap.add_argument("--no-lessons", action="store_true", help="do not add lessons to the `lessons` guide")
    ap.add_argument("--redo", action="store_true", help="write a task's skill again even if it is already solved")
    ap.add_argument("--auto-seeds", type=int, default=0, metavar="N",
                    help="choose the practice seeds automatically: scan N seeds (no LLM) and take the extremes plus "
                         "earlier hard cases (replaces --train-seeds); 0 = off")
    ap.add_argument("--scan-first", type=int, default=1, help="first seed of the --auto-seeds scan")
    ap.add_argument("--max-train", type=int, default=6,
                    help="max practice sessions picked by --auto-seeds, shared by all tasks (+2 hard)")
    ap.add_argument("--probe", type=int, default=0, metavar="N",
                    help="probe mode: the LLM may run up to N experiments on the twin (they may read the truth) "
                         "before and while writing the skill; 0 = off")
    ap.add_argument("--probe-seeds", type=int, nargs="*", default=None,
                    help="seeds the experiments run on (default: the first 2 practice seeds)")
    ap.add_argument("--probe-timeout", type=int, default=900,
                    help="seconds per experiment run (the earlier setup steps of the chain included) before it is killed")
    ap.add_argument("--no-plans", action="store_true", help="ignore the experiment plans in plans/")
    ap.add_argument("--pictures", type=int, default=8,
                    help="show Claude up to N recorded pictures after each experiment and each test (0 = none)")
    ap.add_argument("--start", choices=["chain", "jury"], default="chain",
                    help="how a particle task starts: 'chain' = after our solved aperture, height and focus skills "
                         "(real-world order); 'jury' = as in the jury's bench, right after the C2 task only (height "
                         "usually far off, out of focus), so the skill must fix height and focus itself")
    args = ap.parse_args()
    os.environ["FACTORY_START"] = args.start          # read by runner.setup() in the runner subprocesses
    global USE_PLANS, PICTURES_PER_MESSAGE
    USE_PLANS = not args.no_plans
    PICTURES_PER_MESSAGE = args.pictures
    fac = Factory(args)
    try:
        if fac.a.auto_seeds:
            print("\n=== practice sessions (one shared set for all tasks) ===")
            fac.pick_seeds("session")
        for task in fac.a.tasks:
            if fac.is_solved(task) and not fac.a.redo:
                print(f"\n=== {task} === already solved ({fac.state[task]['status']}); skipped, 0 LLM calls")
            else:
                fac.make(task)
            fac.save_log()
    finally:
        fac.save_log()


if __name__ == "__main__":
    main()
