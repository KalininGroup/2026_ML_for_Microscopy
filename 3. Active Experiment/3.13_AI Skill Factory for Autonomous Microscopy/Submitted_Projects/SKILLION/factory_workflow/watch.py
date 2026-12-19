"""Agent 1, the real-time test watcher (no LLM): follows runs/events.jsonl and prints one line per event that matters.

    python watch.py [--run RUN_ID] [--stall-min 15] [--usd-warn 15] [--no-analyst]

Without --run it waits for the next run_start and follows that run. Prints:
  ITER   it N stage: success, mean time, score (and FATAL / static reject)
  MEM    lessons added, votes, retired lessons (P1, P2)
  END    freeze / val failed / give up / run end, then exits
  ALERT  another run touching the twin at the same time, no event for --stall-min minutes, run spend over --usd-warn,
         an evaluator crash
  ANALYST after every evaluated iteration (and at the end), Agent 2 runs in the background: `claude -p` in read-only
         mode (Read/Grep/Glob only, no API key: the Claude Code subscription), per-iteration brief of
         analyst_prompt.md. Its answer is appended to analyses/<date> <task> run <RUN>.md and its
         recommendation (continue / STOP) is printed as one line.
With --run the watcher first replays that run's past events, so an iteration evaluated before it started is analysed.
Meant to be run under a monitor that turns each line into a notification."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVENTS = Path(os.environ.get("SF_RUNS", HERE / "runs")) / "events.jsonl"
LEDGER = EVENTS.parent / "api_spend.json"
TWIN_KINDS = {"prepare", "run_skill", "call", "set"}
VAULT = HERE / "analyses"                     # analyst notes (not versioned)
_lock = threading.Lock()
ANALYST_PROMPT = """You are agent 2 (test analyst) in PER-ITERATION MODE. One-off task: change nothing (you only have Read, Grep and
Glob). First read {here}/analyst_prompt.md, section "Per-iteration mode".
Run {run}, task {task}, iteration {it} ({stage}) has just been evaluated: {summary}.
Folder: {here}/runs/{run}/{task}/ (itNN/answer.md, itNN/skill.py, itNN/<stage>/eval.json, .png thumbnails).
Events: {here}/runs/events.jsonl (Grep for "{run}", do not read the whole file). Lessons: {here}/docs/lessons.md.
Selector: {here}/skillfactory/selector.py. Compare with the best version, on the same seeds.
Task history: {here}/runs/history_{task}.md. Guard: {here}/runs/guard-{run}.log. Reference: the "Current context"
section of analyst_prompt.md. Also read the section "Before every recommendation".
Answer ONLY with the Markdown block to append to the note (in English, 6 lines at most, the first one starting with
"### it{it}", plus the section "#### Conclusions for the factory's autonomy" when it is asked for), and end with one
exact line "RECOMMENDATION: continue" or "RECOMMENDATION: STOP - <reason>"."""


def out(tag, text):
    print("%s %s %s" % (time.strftime("%H:%M:%S"), tag, text), flush=True)


def spent():
    try:
        return float(json.loads(LEDGER.read_text())["usd"])
    except Exception:
        return 0.0


def note_path(run, task):
    return VAULT / ("%s %s run %s.md" % (time.strftime("%Y-%m-%d"), task, run.split("-")[-1]))


def analyse(run, task, it, stage, summary):
    """Agent 2 in the background; appends to the analysis note, prints one ANALYST line. Each (iteration, stage) is
    analysed once: a re-armed watcher replays the run but skips what runs/<RUN>/analysed.txt lists."""
    reg = EVENTS.parent / run / "analysed.txt"
    key = "it%s %s" % (it, stage)
    with _lock:
        done = reg.read_text().splitlines() if reg.exists() else []
        if key in done:
            return
        reg.parent.mkdir(parents=True, exist_ok=True)
        with reg.open("a") as fh:
            fh.write(key + "\n")

    def work():
        # ANALYST_USE_API=1: bill the analyst to the API key (when the subscription limit is reached)
        env = dict(os.environ) if os.environ.get("ANALYST_USE_API") == "1" else \
            {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        prompt = ANALYST_PROMPT.format(here=HERE, run=run, task=task, it=it, stage=stage, summary=summary)
        t0 = time.time()
        try:
            p = subprocess.run(["claude", "-p", prompt, "--allowedTools", "Read", "Grep", "Glob",
                                "--disallowedTools", "Bash", "Edit", "Write", "NotebookEdit", "WebFetch", "WebSearch"],
                               cwd=str(HERE), env=env, capture_output=True, text=True, timeout=900)
            txt = (p.stdout or "").strip() or ("(no answer, rc=%d) %s" % (p.returncode, (p.stderr or "")[-300:]))
        except Exception as ex:
            txt = "(analyst failed: %r)" % ex
        f = note_path(run, task)
        with _lock:
            VAULT.mkdir(exist_ok=True)
            head = "" if f.exists() else ("# Analysis %s - run %s\n\n## Iteration by iteration\n" % (task, run))
            with f.open("a") as fh:
                fh.write(head + "\n" + txt + "\n")
        m = re.search(r"RECOMMENDATION:\s*(.+)", txt)
        out("ANALYST", "%s it%s (%s, %.0f s): %s | note: %s" % (task, it, stage, time.time() - t0,
                                                               m.group(1).strip() if m else "no recommendation line",
                                                               f.name))
    threading.Thread(target=work, daemon=False).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--stall-min", type=float, default=15)
    ap.add_argument("--usd-warn", type=float, default=15)
    ap.add_argument("--no-analyst", action="store_true")
    a = ap.parse_args()
    run, usd0, warned_usd = a.run, spent(), False
    f = EVENTS.open()
    if not a.run:
        f.seek(0, 2)                                       # with --run: replay that run from its start
    last, stalled, foreign = time.time(), False, set()
    started = time.time()
    out("WATCH", "following %s" % (run or "the next run"))
    while True:
        line = f.readline()
        if not line:
            time.sleep(1)
            if run and time.time() - last > a.stall_min * 60 and not stalled:
                out("ALERT", "no event from %s for %.0f min (LLM call stuck, twin down or process dead?)"
                    % (run, a.stall_min))
                stalled = True
            if run and not warned_usd and spent() - usd0 > a.usd_warn:
                out("ALERT", "run spend $%.2f > $%.0f" % (spent() - usd0, a.usd_warn))
                warned_usd = True
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        k, r = e.get("kind"), e.get("run")
        if run is None and k == "run_start" and e.get("model") != "bench (no LLM)":
            run, usd0 = r, spent()
            out("START", "%s tasks %s" % (r, e.get("tasks")))
        if r != run:
            if run and k in TWIN_KINDS and r not in foreign and e.get("ts", 0) >= started - 5:   # live events only
                foreign.add(r)
                out("ALERT", "run %s is driving the twin at the same time as %s: results of both are unreliable"
                    % (r, run))
            continue
        last, stalled = time.time(), False
        t, it = e.get("task", ""), e.get("it")
        if k == "report" and str(e.get("stage", "")).startswith("probe") and not e.get("fatal"):
            out("INFO", "%s seed survey done (%d seeds)" % (t, len(e.get("seeds") or [])))
        elif k == "report":
            msg = "%s it%s %s seeds %s: success %.0f%%, %.1f s, score %.3f" % (
                t, it, e.get("stage"), e.get("seeds"), 100 * e.get("success_rate", 0), e.get("mean_seconds", 0),
                e.get("score", 0))
            if e.get("fatal"):
                out("ALERT", msg + " | FATAL " + str(e["fatal"])[-200:].replace("\n", " "))
            else:
                out("ITER", msg)
            if not a.no_analyst:
                analyse(run, t, it, e.get("stage"), msg)
        elif k == "reject":
            out("ITER", "%s it%s static check rejected: %s" % (t, it, "; ".join(e.get("errors", []))[:200]))
        elif k == "seed_selection":
            out("INFO", "%s seeds smoke %s train %s val %s" % (t, e.get("smoke"), e.get("train"), e.get("val")))
        elif k == "status" and e.get("src") == "memory" and ("lesson" in e.get("text", "") or "vote" in
                                                              e.get("text", "") or "duplicate" in e.get("text", "")):
            out("MEM", "%s it%s %s" % (t, it, e["text"]))
        elif k in ("frozen", "val_failed", "give_up"):
            out("END", "%s %s %s" % (t, k, {x: e.get(x) for x in ("best_it", "val_success", "holdout_success",
                                                                 "holdout_score", "val_missed_conditions") if x in e}))
        elif k == "answer" and e.get("src") == "llm":
            out("INFO", "%s it%s LLM answer, %s s, total spend this run $%.2f" % (t, it, e.get("seconds"),
                                                                                spent() - usd0))
        elif k == "run_end":
            out("END", "run %s finished in %.0f min, spend $%.2f, frozen %s" % (
                run, e.get("seconds", 0) / 60, spent() - usd0, e.get("frozen")))
            return


if __name__ == "__main__":
    main()
