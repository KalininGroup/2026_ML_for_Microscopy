"""Command line: run a task solver locally (public simulator page) or as a practice run on the server.

    python -m semhunt.run particle-find --local --seeds 1-10
    SEMTWIN_API_KEY=... python -m semhunt.run particle-find --practice -n 3

A scoring run (one attempt, no restart, on the public leaderboard) needs both flags and a streak of accepted
practice runs in runs/ledger.jsonl:

    SEMTWIN_API_KEY=... python -m semhunt.run particle-find --scoring --i-understand-one-attempt
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .harness import local_run, practice_run, practice_streak, scoring_run
from .tasks import ALL, TASKS


def _seeds(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _line(r: dict) -> str:
    err = r.get("error")
    e = "" if err is None else (f" err {err * 100:.2f}%" if r["task"] in ("particle-size", "patch-unetched", "cone-angle") else f" err {err * 1e6:.3f} um")
    b = r["budget"]
    return (f"{'OK ' if r.get('correct') else 'BAD'} {r['task']} {r.get('specimen', '')} seed={r.get('seed', '-')} {r.get('reason')}{e}"
            f" | actions {b['actions_used']} sim {b['sim_s']:.1f}s wall {r.get('wall_used') or b['wall_s']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=sorted(ALL))
    ap.add_argument("--local", action="store_true", help="run on the local simulator page")
    ap.add_argument("--practice", action="store_true", help="practice run on the server (zero points)")
    ap.add_argument("--seeds", default="1-5")
    ap.add_argument("-n", type=int, default=1, help="number of practice runs")
    ap.add_argument("--scoring", action="store_true", help="THE scoring run of this task (one attempt)")
    ap.add_argument("--i-understand-one-attempt", action="store_true", dest="one_attempt")
    ap.add_argument("--um", action="store_true", help="THE run of this measurement in challenge 3.3 (um-<task>): one submission, no "
                    "restart, no practice twin; needs --i-understand-one-attempt and the key of a 3.3 operator")
    ap.add_argument("--min-streak", type=int, default=5, help="accepted practice runs in a row required before scoring")
    ap.add_argument("--force", action="store_true", help="skip the practice-streak check (not the one-attempt rule)")
    ap.add_argument("--any-moment", action="store_true", dest="any_moment",
                    help="scoring: start even if the line is slow or the machine busy (every second costs 1.1 points)")
    ap.add_argument("--dry", action="store_true", help="with --um: make every check and start nothing")
    ap.add_argument("--streak", action="store_true", help="print the practice streak of the task and exit")
    ap.add_argument("--by-description", action="store_true", dest="by_description",
                    help="practice: choose the protocol from the task's description (planner.py); the task name only opens the run")
    ap.add_argument("--describe-as", default=None, help="with --by-description: a JSON file {brief, answer?, specimen?} read "
                    "in place of the server's description (a test of the reader)")
    ap.add_argument("--save", action="store_true", help="keep the frames and the trace of local runs")
    ap.add_argument("--echo", action="store_true")
    ap.add_argument("--cfg", default="{}", help="JSON options for the local task set-up (specimen, dust, astig, ...)")
    a = ap.parse_args(argv)
    res = []
    if a.streak:
        print(a.task, "practice streak:", practice_streak(a.task))
        return 0
    if a.um:
        from .harness import um_run
        if a.dry:                       # every check of a 3.3 run, read-only: nothing is started
            r = um_run(a.task, echo=False, any_moment=True, dry=True)
            print(a.task, "ready (reader agrees, answer format as rehearsed, available); line:", r["preflight"], flush=True)
            return 0
        if not a.one_attempt or a.scoring or a.local or a.practice:
            ap.error("--um needs --i-understand-one-attempt and none of --scoring, --local, --practice")
        r = um_run(a.task, echo=a.echo, any_moment=a.any_moment)
        print(_line(r), "| score", r.get("score"), "| final", r.get("final"), flush=True)
        if r.get("traceback"):
            print(r["traceback"])
        return 0
    if a.scoring or a.one_attempt:
        if not (a.scoring and a.one_attempt):
            ap.error("a scoring run needs both --scoring and --i-understand-one-attempt")
        if a.local or a.practice:
            ap.error("--scoring cannot be combined with --local or --practice")
        r = scoring_run(a.task, echo=a.echo, min_streak=a.min_streak, force=a.force, any_moment=a.any_moment)
        print(_line(r), "| score", r.get("score"), "| final", r.get("final"), flush=True)
        if r.get("traceback"):
            print(r["traceback"])
        return 0
    if a.local:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        from plab import PAGE
        from .pagesim.page import PageSim
        with PageSim(PAGE) as sim:
            for seed in _seeds(a.seeds):
                r = local_run(sim, a.task, seed, root="runs" if a.save else None, echo=a.echo, **json.loads(a.cfg))
                res.append(r); print(_line(r), flush=True)
                if r.get("traceback"):
                    print(r["traceback"])
    elif a.practice:
        for _ in range(a.n):
            r = practice_run(a.task, echo=a.echo, by_description=a.by_description,
                             describe_as=json.load(open(a.describe_as)) if a.describe_as else None)
            res.append(r); print(_line(r), flush=True)
            if r.get("plan"):
                pl = r["plan"]
                print(f"   plan: {pl['protocol']} (from {pl['source']}), answer in {pl['unit']}" + ("".join("\n   " + n for n in pl["notes"])), flush=True)
            if r.get("traceback"):
                print(r["traceback"])
            if "no restarts left" in str(r.get("reason")):
                print("this key has used its 1000 practice starts of the task: stopped", flush=True)
                break
            if r.get("opened") is False:
                time.sleep(20.0)                 # the start was refused or lost: not at once again
    else:
        ap.error("choose --local or --practice")
    ok = [r for r in res if r.get("correct")]
    errs = [r["error"] for r in res if r.get("error") is not None]
    print(f"{len(ok)}/{len(res)} accepted" + (f"; error median {np.median(errs):.4g} max {np.max(errs):.4g}" if errs else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
