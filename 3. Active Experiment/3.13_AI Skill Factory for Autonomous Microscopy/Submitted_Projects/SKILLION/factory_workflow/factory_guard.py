"""Guardrails for a factory run (no LLM, no twin): follows runs/events.jsonl and STOPS the run when it is working for
nothing. Prints one line per decision (GUARD ...), meant to run under a monitor.

    python factory_guard.py --run RUN_ID --pid PID [--max-hours 4] [--stall-min 30] [--patience 3]

Stop rules (first one that fires):
  1. wall time     : the run has been going for more than --max-hours.
  2. stall         : no event of the run for --stall-min minutes (LLM call stuck, twin down, process hung).
  3. no progress   : --patience evaluated iterations in a row without beating the best (train evidence first, then
                     success rate, then score) -> the loop is going round in circles.
  4. analyst       : the per-iteration analyst (watch.py, note in analyses/) says STOP twice in a row.
  5. dead ends     : 3 iterations in a row with no twin evaluation (no code / static check rejected).
  6. foreign run   : another run drives the twin at the same time (results of both unreliable).
Rule 3 first waits (the analyst only runs on evaluated iterations, so rule 5 does not) (max 15 min) for the analyst's note on the iteration that fires it, so every stop
comes with its 'Conclusions pour l'autonomie de l'usine'.
Stopping = SIGTERM to the run's children (evaluator, claude -p) then to the run itself; the twin is left running."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVENTS = Path(os.environ.get("SF_RUNS", HERE / "runs")) / "events.jsonl"
VAULT_ANALYSES = HERE / "analyses"
TWIN_KINDS = {"prepare", "run_skill", "check", "call", "set"}


def say(tag, text):
    print("%s GUARD %-8s %s" % (time.strftime("%H:%M"), tag, text), flush=True)


def stop(pid, why):
    say("STOP", why)
    kids = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    for k in kids:                                           # grandchildren first (evaluator workers, claude -p)
        for g in subprocess.run(["pgrep", "-P", k], capture_output=True, text=True).stdout.split():
            _kill(int(g))
        _kill(int(k))
    _kill(pid)
    say("STOP", "SIGTERM sent to run pid %d and %d children; the twin keeps running" % (pid, len(kids)))


def _kill(p):
    try:
        os.kill(p, signal.SIGTERM)
    except ProcessLookupError:
        pass


def wait_analyst(run, it, stage, max_min=15.0):
    """Before a stop on rules 3/5: let the analyst write its note on the iteration that triggers it (with its
    'Conclusions pour l'autonomie de l'usine'), so the stop comes with the factory lesson. watch.py logs
    'ANALYST <task> it<N> (<stage>' in runs/watch-<RUN>.log when the note is written."""
    log = EVENTS.parent / ("watch-%s.log" % run)
    tag = re.compile(r"ANALYST \S+ it%s \(%s" % (it, stage))
    say("WAIT", "rule fired at it%s %s: waiting for the analyst note (max %.0f min)" % (it, stage, max_min))
    t0 = time.time()
    while time.time() - t0 < max_min * 60:
        if log.exists() and tag.search(log.read_text()):
            say("WAIT", "analyst note on it%s written after %.0f s" % (it, time.time() - t0))
            return
        time.sleep(10)
    say("WAIT", "no analyst note after %.0f min, stopping anyway" % max_min)


def analyst_verdicts(run):
    """RECOMMENDATION lines of the analyst notes of this run, in order."""
    out = []
    for f in sorted(VAULT_ANALYSES.glob("*%s*.md" % run)):
        out += re.findall(r"RECOMMENDATION\s*:\s*(continue|STOP)", f.read_text(), re.I)
    return [v.lower().startswith("stop") for v in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--stall-min", type=float, default=30.0)
    ap.add_argument("--patience", type=int, default=3)
    a = ap.parse_args()
    f = EVENTS.open()
    t_start, last = None, time.time()
    best, since_best, dead, seen_reports, foreign = None, 0, 0, set(), set()
    say("ON", "run %s pid %d: max %.1f h, stall %.0f min, patience %d iterations, analyst STOP x2, 3 dead ends"
        % (a.run, a.pid, a.max_hours, a.stall_min, a.patience))
    live = False
    while True:
        try:
            os.kill(a.pid, 0)
        except ProcessLookupError:
            say("END", "run process %d has exited" % a.pid)
            return
        line = f.readline()
        if not line:
            live = True
            time.sleep(2)
            now = time.time()
            if t_start and now - t_start > a.max_hours * 3600:
                return stop(a.pid, "rule 1 wall time: %.1f h > %.1f h" % ((now - t_start) / 3600, a.max_hours))
            if now - last > a.stall_min * 60:
                return stop(a.pid, "rule 2 stall: no event for %.0f min" % ((now - last) / 60))
            v = analyst_verdicts(a.run)
            if len(v) >= 2 and v[-1] and v[-2]:
                return stop(a.pid, "rule 4 analyst: STOP on the last two iterations")
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        r, k = e.get("run"), e.get("kind")
        if r != a.run:
            if live and k in TWIN_KINDS and r and r not in foreign:
                foreign.add(r)
                return stop(a.pid, "rule 6 foreign run %s is driving the twin" % r)
            continue
        if t_start is None:
            t_start = e.get("ts", time.time())
        last = time.time() if live else last
        if not live:
            last = time.time()
        stage = str(e.get("stage", ""))
        if k == "report" and not stage.startswith("probe") and stage in ("smoke", "train"):
            it = e.get("it")
            key = (it, stage)
            if key in seen_reports:
                continue
            seen_reports.add(key)
            if stage == "smoke" and e.get("success_rate", 0) == 1.0:
                continue                                     # train follows in the same iteration
            dead = 0
            cand = (stage == "train", e.get("success_rate", 0), e.get("score", 0))
            if best is None or cand > best[0]:
                best, since_best = (cand, it), 0
                say("BEST", "it%s %s success %.0f%% score %.3f" % (it, stage, 100 * cand[1], cand[2]))
            else:
                since_best += 1
                say("NOGAIN", "it%s %s success %.0f%% score %.3f, best still it%s (%d/%d without progress)"
                    % (it, stage, 100 * cand[1], cand[2], best[1], since_best, a.patience))
                if since_best >= a.patience:
                    wait_analyst(a.run, it, stage)
                    return stop(a.pid, "rule 3 no progress: %d evaluated iterations without beating it%s"
                                % (since_best, best[1]))
        elif k in ("reject",) or (k == "status" and e.get("src") == "orchestrator" and "no code" in e.get("text", "")):
            dead += 1
            say("DEAD", "it%s no twin evaluation (%d/3)" % (e.get("it"), dead))
            if dead >= 3:
                return stop(a.pid, "rule 5 dead ends: 3 iterations in a row with no evaluation")
        elif k in ("frozen", "val_failed", "give_up", "vs_reference"):
            say("END", "%s %s" % (k, {x: e.get(x) for x in ("best_it", "val_success", "holdout_success",
                                                             "holdout_score", "reached_reference", "score_gap")
                                      if x in e}))
        elif k == "run_end":
            say("END", "run finished")
            return


if __name__ == "__main__":
    main()
