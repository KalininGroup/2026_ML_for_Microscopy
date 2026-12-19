"""The only door to a scored run, for challenges 3.2 (hunt-...) and 3.3 (um-...).

    python scored_run.py hunt-pad-crack                          check only: reads the rules and our status, starts nothing
    python scored_run.py hunt-pad-crack --rehearse               the same steps on a practice sample (3.2) or in the sandbox (3.3)
    python scored_run.py hunt-pad-crack --use-my-only-attempt    THE SCORED RUN. Needs the team's OK and the task name typed again
    python scored_run.py hunt-pad-crack --use-my-only-attempt --resume      solve again inside a scored run that stopped open

One answer for each operator and task, no restart. The clock is wall-clock time and cannot be stopped.
Every call is written to outputs/scored/<task>_<time>/calls.jsonl, with all images. On any error, or if the answer is not
plausible, it solves once more inside the same run, then stops WITHOUT sending an answer; the run stays open until its 600 s are over and --resume tries again.
"""
import argparse
import json
import sys
import time
import traceback
from math import exp
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "c3_03_sem_metrology")]
import hunt
import metro
from semlib.scope import connect, open_sandbox, open_task, patient

OUT = HERE.parents[1] / "outputs/scored"
FORMULA = "base * q * exp(-t / t_ref) * exp(-charge / dose_ref) - alarm_penalty * alarms - attempt_penalty * (attempt - 1)"

# Plausible answers: what these specimens showed in practice, with a wide margin. Only to catch a gross failure.
RANGE = {
    "hunt-particle-size": (2e-6, 20e-6), "hunt-patch-unetched": (10e-6, 90e-6), "hunt-cone-angle": (.02, .45),
    "um-mems-width": (1.5e-6, 8e-6), "um-mems-gap": (.4e-6, 6e-6), "um-mems-pitch": (8e-6, 40e-6), "um-tilt-height": (1e-6, 40e-6),
    "um-asic-pad": (40e-6, 130e-6), "um-asic-m1-width": (.08e-6, .6e-6), "um-asic-m2-width": (.12e-6, .9e-6),
    "um-asic-m3-width": (.15e-6, 1.2e-6), "um-asic-m4-width": (.25e-6, 2.5e-6), "um-lens-diameter": (150e-6, 800e-6),
    "um-lens-period": (.25e-6, .8e-6), "um-lens-pillar-diameter": (.08e-6, .5e-6), "um-pic-grating-pitch": (.4e-6, 1.6e-6),
    "um-pic-grating-duty": (.2, .85), "um-pic-spiral-pitch": (1e-6, 10e-6), "um-pic-cladding": (1.2, 12.)}


class Recorder:
    """Passes every call to the session and writes it, with the reply, to calls.jsonl."""

    def __init__(self, session, path):
        self._s, self._f = session, open(path, "a")

    def __getattr__(self, name):
        x = getattr(self._s, name)
        if not callable(x):
            return x

        def call(*a, **k):
            row = dict(time=round(time.time(), 3), call=name, args=a, kw=k)
            try:
                r = x(*a, **k)
                row["reply"] = r if isinstance(r, dict) else str(type(r).__name__)
                return r
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                self._f.write(json.dumps(row, default=str) + "\n")
                self._f.flush()
        return call


def check(task, which, resume=False):
    """Read-only: GET requests. Returns the task description, or stops."""
    c = connect(which)
    me, d = patient(c.me), patient(lambda: c.challenge(task))
    b, s = d["budget"], d["scoring"]
    print(f"{task}: {d['title']}\n  operator {me['operator']} of {me['team']}, competition {me['competition']['state']}, "
          f"ends {me['competition']['ends']}\n  status {d['status']}, answers left {d['attempts_left']}, restart {d['restart']}"
          f"\n  budget {b['time']:g} s of {d['timing']} time, {b['actions']} actions, {b['attempts']} answer"
          f"\n  score = {s['formula']}\n  base {s['base']:g}, t_ref {s['t_ref']:g} s, alarm -{s['alarm_penalty']:g}"
          f"\n  accepted when {d['answer_format']['accepted_when']} (tolerance {d['answer_format'].get('tolerance')} "
          f"{d['answer_format'].get('tolerance_unit')})")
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
        wrong.append(f"other sessions are open on this key ({', '.join(others)}): close them first, at most two are allowed")
    for w in wrong:
        print("  STOP:", w)
    if wrong:
        sys.exit(2)
    print("  all checks passed")
    return d


def run(task, which, scored):
    out = OUT / f"{task}_{time.strftime('%m%d_%H%M%S')}{'' if scored else '_rehearsal'}"
    out.mkdir(parents=True)
    actions = 150 if which == "hunt" else 180
    wrap = lambda s: Recorder(s, out / "calls.jsonl")
    m, row = None, dict(task=task, scored=scored, start=time.strftime("%F %T"))
    save = lambda: (out / "result.json").write_text(json.dumps(row, indent=1, default=str))
    save()
    try:                                      # from here on, also while the run is being opened, a failure explains what to do
        if scored:
            m = open_task(which, task, allow_scored=True, log=out, max_actions=actions, wrap=wrap, max_wall=560)
        elif which == "hunt":
            m = open_task(which, "try-" + task, log=out, max_actions=actions, wrap=wrap, max_wall=560)
        else:
            m = open_sandbox(which, metro.SOLVERS[task][0], int(time.time()) % 900000 + 1, log=out, max_actions=actions,
                             wrap=wrap, max_wall=560)
        for second in (False, True):          # nothing is sent in this loop: a failure is solved once more in the same run
            try:
                ans = hunt.SOLVERS[task](m) if which == "hunt" else dict(value=metro.SOLVERS[task][1](m))
                row["answer"] = ans = {k: float(v) for k, v in ans.items()}
                row["server"] = patient(m.s.state).get("run")
                save()
                print("ANSWER", ans, "server clock and actions:", row["server"])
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
            print("RESULT", row["result"])
        if row["server"] or not scored:
            t = row["server"]["time_used"] if row["server"] else .62 * (time.time() - m.wall0)
            e = exp(-t / (900 if which == "hunt" else 500))
            print(f"a right answer after {t:.0f} s is worth {500 * e:.0f} to {1000 * e:.0f} points")
    except BaseException as e:
        row["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        if scored:
            print("\nSTOPPED WITHOUT A CONFIRMED ANSWER. Check the status first:  python scored_run.py", task,
                  "\nIf it is still 'open' and less than 600 s old:  python scored_run.py", task, "--use-my-only-attempt --resume")
    finally:
        save()
        if m and not scored:
            m.close()
    print("saved in", out)
    return "error" not in row


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)       # the scored option must be written in full
    a.add_argument("task", choices=[*hunt.SOLVERS, *metro.SOLVERS])
    g = a.add_mutually_exclusive_group()
    g.add_argument("--rehearse", action="store_true")
    g.add_argument("--use-my-only-attempt", action="store_true", dest="scored")
    a.add_argument("--resume", action="store_true")
    a = a.parse_args()
    which = "hunt" if a.task.startswith("hunt-") else "metro"
    if a.resume and not a.scored:
        sys.exit("--resume only goes with --use-my-only-attempt")
    if a.rehearse:
        sys.exit(0 if run(a.task, which, False) else 1)
    check(a.task, which, a.resume)
    if not a.scored:
        sys.exit("\nCheck only: nothing was started.")
    print("\nThis uses the only answer of this operator on this task. It cannot be undone.")
    if input(f"Type {a.task} to start: ").strip() != a.task:
        sys.exit("cancelled, nothing was started")
    sys.exit(0 if run(a.task, which, True) else 1)
