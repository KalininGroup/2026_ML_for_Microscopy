"""The only door to a scored run of 3.2 (hunt-...) and 3.3 (um-...), with the fast solver.

    python scored_run.py TASK [--key FILE]                          reads the rules and our status, starts nothing
    python scored_run.py TASK [--key FILE] --rehearse               the same steps on a practice sample (3.2) or in the sandbox (3.3)
    python scored_run.py TASK [--key FILE] --use-my-only-attempt    THE SCORED RUN: the person types the task name again
    ... --use-my-only-attempt --resume                              solve again inside a scored run that stopped open

One answer for each operator and task, no restart, the clock cannot be stopped. If the measurement fails or is not plausible it is
made once more inside the same run; then the program stops WITHOUT an answer, and --resume can try again until 600 s are over.
FILE is the name of a key file in ~/.config/mic_hackathon (default: semtwin_32.json or semtwin_33.json). Everything is saved in
outputs/scored/."""
import guard                                            # first: refuses every scored start that is not confirmed below
import argparse
import json
import sys
import time
import traceback
from math import exp
from pathlib import Path

import fastscope
import hunt
import metro
import rig
from semlib.scope import patient

OUT = Path(__file__).resolve().parents[2] / "scored"
FORMULA = "base * q * exp(-t / t_ref) * exp(-charge / dose_ref) - alarm_penalty * alarms - attempt_penalty * (attempt - 1)"
RANGE = {                                               # wide limits: only to catch a gross failure
    "hunt-particle-size": (2e-6, 20e-6), "hunt-patch-unetched": (10e-6, 90e-6), "hunt-cone-angle": (.02, .45),
    "um-mems-width": (1.5e-6, 8e-6), "um-mems-gap": (.4e-6, 6e-6), "um-mems-pitch": (8e-6, 40e-6), "um-tilt-height": (1e-6, 40e-6),
    "um-asic-pad": (40e-6, 130e-6), "um-asic-m1-width": (.08e-6, .6e-6), "um-asic-m2-width": (.12e-6, .9e-6),
    "um-asic-m3-width": (.15e-6, 1.2e-6), "um-asic-m4-width": (.25e-6, 2.5e-6), "um-lens-diameter": (150e-6, 800e-6),
    "um-lens-period": (.25e-6, 1.2e-6), "um-lens-pillar-diameter": (.08e-6, .7e-6), "um-pic-grating-pitch": (.4e-6, 1.6e-6),
    "um-pic-grating-duty": (.2, .85), "um-pic-spiral-pitch": (1e-6, 10e-6), "um-pic-cladding": (1.2, 12.)}


def check(task, key, resume):
    c = rig.client(key)
    me, d = patient(c.me), patient(lambda: c.challenge(task))
    b, s = d["budget"], d["scoring"]
    print(f"{task}: {d['title']}\n  operator {me['operator']} of {me['team']}, competition {me['competition']['state']}\n  status {d['status']}, "
          f"answers left {d['attempts_left']}\n  budget {b['time']:g} s of {d['timing']} time, {b['actions']} actions\n  score = {s['formula']}, t_ref {s['t_ref']:g} s")
    wrong = []
    if me["competition"]["state"] != "open":
        wrong.append("the competition is not open")
    if d["status"] != ("open" if resume else "available"):
        wrong.append(f"the status is {d['status']}, expected {'open' if resume else 'available'}")
    if d["attempts_left"] != 1 or b["attempts"] != 1 or d["restart"]:
        wrong.append("the rules on attempts changed")
    if s["custom"] or s["formula"] != FORMULA or d["timing"] != "wall" or b["time"] != 600:
        wrong.append("the scoring rule or the clock changed: read them again")
    others = [x.challenge or "sandbox" for x in patient(c.sessions) if x.challenge != task]
    if others:
        wrong.append(f"other sessions are open on this key ({', '.join(others)}): close them first")
    for w in wrong:
        print("  STOP:", w)
    if wrong:
        sys.exit(2)
    print("  all checks passed")


def run(task, key, mode):
    which, scored = ("hunt" if task.startswith("hunt-") else "metro"), mode == "scored"
    out = OUT / f"{task}_{time.strftime('%m%d_%H%M%S')}{'' if scored else '_rehearsal'}"
    out.mkdir(parents=True)
    kw = dict(log=out, max_actions=150 if which == "hunt" else 180, max_wall=560, max_time=600.)
    row, m = dict(task=task, key=key, scored=scored, start=time.strftime("%F %T")), None
    save = lambda: (out / "result.json").write_text(json.dumps(row, indent=1, default=str))
    save()
    try:
        if scored:
            m = fastscope.open_run(task, key, **kw)
        elif which == "hunt":
            m = fastscope.open_practice(task, key, **kw)
        else:
            m = fastscope.open_sand(metro.SOLVERS[task][0], int(time.time()) % 900000 + 1, name=key, **kw)
        for second in (False, True):
            try:
                ans = hunt.SOLVERS[task](m) if which == "hunt" else dict(value=metro.SOLVERS[task][1](m))
                m.flush()                                # position tasks: the stage must be at the answer
                row["answer"] = ans = {k: float(v) for k, v in ans.items()}
                lo, hi = RANGE.get(task, (-600e-6, 600e-6))
                if not all(lo < v < hi for v in ans.values()):
                    raise ValueError(f"answer outside the plausible range {lo:g} .. {hi:g}: not sent")
                break
            except Exception as e:
                if second or time.time() - m.wall0 > 330:
                    raise
                row["first_failure"] = f"{type(e).__name__}: {e}"
                print("\nFAILED, nothing sent:", row["first_failure"], "\nSolving once more inside the same run.\n", flush=True)
        if which == "hunt" or scored:
            row["result"] = patient(lambda: m.s.submit(**ans))
        row["counted_time"] = next((x[3] for x in m.trace[::-1] if x[3]), None)
        print("ANSWER", ans, "\nRESULT", row.get("result"), "\ncounted time about", row["counted_time"], "s")
        if row["counted_time"]:
            e = exp(-row["counted_time"] / (900 if which == "hunt" else 500))
            print(f"a right answer at this time is worth {500 * e:.0f} to {1000 * e:.0f} points")
    except BaseException as e:
        row["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        if scored:
            print("\nSTOPPED WITHOUT A CONFIRMED ANSWER. If the status is still 'open' and less than 600 s have passed, at once:\n"
                  f"  python scored_run.py {task} --key {key} --use-my-only-attempt --resume")
    finally:
        save()
        if m:
            m.finish(give_up=not scored)
    print("saved in", out)
    return "error" not in row


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    a.add_argument("task", choices=[*hunt.SOLVERS, *metro.SOLVERS])
    g = a.add_mutually_exclusive_group()
    g.add_argument("--rehearse", action="store_true")
    g.add_argument("--use-my-only-attempt", action="store_true", dest="scored")
    a.add_argument("--resume", action="store_true")
    a.add_argument("--key")
    a = a.parse_args()
    key = a.key or ("semtwin_32.json" if a.task.startswith("hunt-") else "semtwin_33.json")
    if a.resume and not a.scored:
        sys.exit("--resume only goes with --use-my-only-attempt")
    if a.rehearse:
        sys.exit(0 if run(a.task, key, "rehearse") else 1)
    check(a.task, key, a.resume)
    if not a.scored:
        sys.exit("\nCheck only: nothing was started.")
    print("\nThis uses the only answer of this operator on this task. It cannot be undone.")
    if input(f"Type {a.task} to start: ").strip() != a.task:
        sys.exit("cancelled, nothing was started")
    guard.ALLOWED.add(a.task)
    sys.exit(0 if run(a.task, key, "scored") else 1)
