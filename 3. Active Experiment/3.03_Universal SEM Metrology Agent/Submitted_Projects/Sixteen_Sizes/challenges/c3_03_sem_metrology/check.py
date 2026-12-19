"""Repeatability over new specimens: every measurement on each seed, from two random starts on the first one.

    python check.py --seeds 401 402 403 --tag test1            sandbox only, ungraded; about 25 minutes for each specimen
    python check.py --table test1                              summary of the saved values
"""
import argparse
import json
import sys
import time
import traceback
from collections import defaultdict

import metro
from run import ROOT
from semlib.scope import open_sandbox

# one visit to the specimen can serve several tasks
GROUPS = {
    "mems": ("soimems", lambda m: dict(zip(("um-mems-width", "um-mems-gap", "um-mems-pitch"), metro.mems(m)))),
    "grating": ("photonic", lambda m: dict(zip(("um-pic-grating-pitch", "um-pic-grating-duty"), metro.grating(m)))),
    **{t: (metro.SOLVERS[t][0], lambda m, t=t: {t: metro.SOLVERS[t][1](m)}) for t in metro.SOLVERS
       if not t.startswith(("um-mems", "um-pic-grating"))}}
TOL = {"um-mems-width": 2, "um-mems-gap": 3, "um-mems-pitch": 1, "um-tilt-height": 3, "um-asic-pad": 1.5, "um-asic-m1-width": 4,
       "um-asic-m2-width": 4, "um-asic-m3-width": 2.5, "um-asic-m4-width": 2, "um-lens-diameter": 1, "um-lens-period": 1.5,
       "um-lens-pillar-diameter": 3, "um-pic-grating-pitch": 1, "um-pic-grating-duty": 3, "um-pic-spiral-pitch": 2,
       "um-pic-cladding": 4}


def once(group, seed, start, tag):
    specimen, solve = GROUPS[group]
    log = ROOT / "outputs/3.3" / tag / f"{group}_{seed}_{start}_{time.strftime('%H%M%S')}"
    m = open_sandbox("metro", specimen, seed, start_seed=start, log=log, max_actions=180)
    row = dict(group=group, seed=seed, start=start, tag=tag, time=time.strftime("%F %T"), log=str(log))
    try:
        row["values"] = {k: float(v) for k, v in solve(m).items()}
    except Exception as e:
        traceback.print_exc()
        row["error"] = f"{type(e).__name__}: {e}"
    row.update(sim=round(m.sim, 1), actions=m.actions + 1, wall=round(time.time() - m.wall0), alarm=m.ro.get("touchAlarm"))
    m.close()
    with open(ROOT / "outputs/3.3/check.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print("CHECK", json.dumps(row), flush=True)


def results(tags):
    """The last measurement of each group, seed and start: a group corrected later replaces the older value."""
    last = {}
    for line in open(ROOT / "outputs/3.3/check.jsonl"):
        r = json.loads(line)
        if r["tag"] in tags:
            last[r["group"], r["seed"], r["start"]] = r
    return list(last.values())


def table(tags):
    V, T, bad = defaultdict(dict), defaultdict(list), defaultdict(list)
    for r in results(tags):
        for k, v in r.get("values", {}).items():
            V[k].setdefault(r["seed"], {})[r["start"]] = v
            T[k].append(r["wall"])
        if "error" in r:
            bad[r["group"]].append((r["seed"], r["start"], r["error"]))
    for k in TOL:
        S = V[k]
        rep = [100 * (max(q.values()) / min(q.values()) - 1) for q in S.values() if len(q) > 1]
        print(f"{k:26s} allowed {TOL[k]:3g} %  difference between starts {', '.join(f'{x:.2f}' for x in rep) or '-':14s} %  "
              f"wall {sum(T[k]) / max(len(T[k]), 1):4.0f} s  ", {s: [float(f"{x:.4g}") for x in q.values()] for s, q in S.items()})
    for g, e in bad.items():
        print("ERROR", g, e)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seeds", type=int, nargs="*", default=[401])
    a.add_argument("--twice", type=int, default=1, help="number of seeds measured from two starts")
    a.add_argument("--groups", nargs="*", default=list(GROUPS))
    a.add_argument("--tag", default="dev")
    a.add_argument("--table", nargs="*")
    a = a.parse_args()
    if a.table:
        sys.exit(table(a.table))
    for i, s in enumerate(a.seeds):
        for t in (1, 2) if i < a.twice else (1,):
            for g in a.groups:
                once(g, s, t, a.tag)
