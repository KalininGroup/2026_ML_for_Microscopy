"""Run one measurement task in the sandbox (ungraded, unlimited).

    python run.py um-mems-width --seeds 1 2 3       prints the value for several random specimens

Scored runs are possible only through ../c3_02_sem_defect_hunt/scored_run.py.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from metro import SOLVERS
from semlib.scope import open_sandbox

ROOT = Path(__file__).resolve().parents[2]


def once(task, seed=None, start_seed=None, tag="dev"):
    log = ROOT / "outputs/3.3" / tag / f"{task}_{seed}_{time.strftime('%H%M%S')}"
    specimen, solve = SOLVERS[task]
    m = open_sandbox("metro", specimen, seed, start_seed=start_seed, log=log, max_actions=180)
    row = dict(task=task, seed=seed, start=start_seed, tag=tag, time=time.strftime("%F %T"), log=str(log))
    try:
        row["value"] = float(solve(m))
        row.update(sim=round(m.sim, 1), actions=m.actions + 1, wall=round(time.time() - m.wall0), alarm=m.ro.get("touchAlarm"))
    except Exception as e:
        traceback.print_exc()
        row.update(error=f"{type(e).__name__}: {e}", sim=round(m.sim, 1), actions=m.actions)
    finally:
        m.close()
    with open(ROOT / "outputs/3.3/results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print("RESULT", json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("task", choices=list(SOLVERS))
    a.add_argument("--seeds", type=int, nargs="*", default=[1])
    a.add_argument("--starts", type=int, nargs="*", help="repeat each specimen with these other random starts")
    a.add_argument("--tag", default="dev")
    a = a.parse_args()
    for s in a.seeds:
        for t in a.starts or [None]:
            once(a.task, seed=s, start_seed=t, tag=a.tag)
