"""Run one defect task on practice samples (zero points, unlimited) and submit the answer.

    python run.py hunt-particle-find --n 3          practice samples, three in a row

Scored runs are possible only through scored_run.py.
"""
import argparse
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hunt import SOLVERS
from semlib.scope import open_task, patient

ROOT = Path(__file__).resolve().parents[2]


# allowed errors of the tasks: metres for positions, relative for values
TOLERANCE = {"hunt-particle-find": 2e-6, "hunt-particle-size": .04, "hunt-pad-crack": 1.5e-6, "hunt-track-crack": .6e-6,
             "hunt-track-short": .6e-6, "hunt-patch-etched": 3e-6, "hunt-patch-unetched": .03, "hunt-gap-particle": .45e-6,
             "hunt-cone-angle": .1}


def shifted(ans, d):
    """Answer moved on purpose by d (metres, or relative): still accepted only if our own error is small."""
    if "value" in ans:
        return dict(value=ans["value"] * (1 + random.choice((-d, d))))
    t = random.uniform(0, 2 * math.pi)
    return dict(x=ans["x"] + d * math.cos(t), y=ans["y"] + d * math.sin(t))


def once(task, tag, quiet=False, probe=0.):
    log = ROOT / "outputs/3.2" / tag / f"{task}_{time.strftime('%H%M%S')}"
    m = open_task("hunt", "try-" + task, log=log, verbose=not quiet)
    row = dict(task=task, time=time.strftime("%F %T"), tag=tag, log=str(log))
    try:
        ans = {k: float(v) for k, v in SOLVERS[task](m).items()}
        if probe:
            ans, row["probe"] = shifted(ans, TOLERANCE[task] * probe), probe
        used = patient(m.s.state).get("run")           # what the server counts: time, actions, attempts
        r = patient(lambda: m.s.submit(**ans))
        row.update(server=used, answer=ans, correct=r["correct"], reason=r["reason"], sim=round(m.sim, 1),
                   actions=m.actions + 1, wall=round(time.time() - m.wall0), alarm=m.ro.get("touchAlarm"))
    except Exception as e:
        traceback.print_exc()
        row.update(correct=False, reason=f"{type(e).__name__}: {e}", sim=round(m.sim, 1), actions=m.actions)
    finally:
        m.close()
    with open(ROOT / "outputs/3.2/results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print("RESULT", json.dumps(row), flush=True)
    return row["correct"]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("task", choices=list(SOLVERS))
    a.add_argument("--n", type=int, default=1)
    a.add_argument("--tag", default="dev")
    a.add_argument("--quiet", action="store_true")
    a.add_argument("--probe", type=float, default=0., help="move the answer on purpose by this part of the tolerance")
    a = a.parse_args()
    ok = [once(a.task, a.tag, a.quiet, a.probe) for _ in range(a.n)]
    print(f"{a.task}: {sum(ok)} of {len(ok)} correct")
