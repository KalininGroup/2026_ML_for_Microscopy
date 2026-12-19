"""Aggregate run records into tables: one CSV row per run, one markdown table per task.

    python -m bench.report --tasks S2 --out runs/leaderboard.md

The markdown table has one row per solver and parameter set: mean score, its factors (S2: in-focus fraction and
height RMS; S3: precision, recall and F), instrument time, wall time and cost. The CSV goes next to it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from .run import ALL_TASKS, read_run, runs_dir

FACTORS = {"S2": ("in_focus_fraction", "height_rms_nm"), "S3": ("precision", "recall", "f_score")}
CSV_FIELDS = ("run_id", "task", "seed", "solver", "params", "status", "score", "in_focus_fraction", "height_rms_nm",
              "precision", "recall", "f_score", "instrument_time_s", "wall_time_s", "cost_usd", "n_frames",
              "git_commit", "error")


def load_runs(root: Path, tasks=None, solver=None, status=None) -> list:
    out = []
    for f in sorted(Path(root).glob("*/*/*/run.json")):
        info = read_run(f.parent)
        if info is None:
            continue
        if tasks and info.get("task") not in tasks:
            continue
        if solver and info.get("solver") != solver:
            continue
        if status and info.get("status") != status:
            continue
        out.append(info)
    return out


def row(info: dict) -> dict:
    sc = info.get("score") or {}
    r = {k: info.get(k) for k in ("run_id", "task", "seed", "solver", "status", "instrument_time_s", "wall_time_s",
                                   "n_frames", "git_commit", "error")}
    r["params"] = json.dumps(info.get("params") or {}, sort_keys=True)
    r["score"] = sc.get("score")
    for k in ("in_focus_fraction", "height_rms_nm", "precision", "recall", "f_score"):
        r[k] = sc.get(k)
    r["cost_usd"] = (info.get("cost") or {}).get("usd", 0.0)
    return r


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, float):
        return ("%." + str(nd) + "g") % x
    return str(x)


def markdown(rows: list) -> str:
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    parts = []
    for task in sorted(by_task):
        fac = FACTORS[task[:2]]
        groups = defaultdict(list)
        for r in by_task[task]:
            groups[(r["solver"], r["params"])].append(r)
        head = ["Solver", "Params", "Runs (done)", "Seeds", "Mean score", *fac, "Instrument time (s)",
                "Wall time (s)", "Cost (USD)"]
        lines = ["## %s" % task, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        table = []
        for (solver, params), rs in groups.items():
            done = [r for r in rs if r["status"] == "done"]
            seeds = ",".join(str(r["seed"]) for r in sorted(done, key=lambda r: r["seed"]))
            vals = [solver, "`%s`" % params, "%d (%d)" % (len(rs), len(done)), seeds, _mean(r["score"] for r in done),
                    *[_mean(r[k] for r in done) for k in fac], _mean(r["instrument_time_s"] for r in done),
                    _mean(r["wall_time_s"] for r in done), sum(float(r["cost_usd"] or 0) for r in done)]
            table.append(vals)
        table.sort(key=lambda v: -(v[4] if v[4] is not None else -1))
        lines += ["| " + " | ".join(_fmt(v) for v in vals) + " |" for vals in table]
        parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.report", description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", default="S2,S3", help="S2-a,S2-b or S2 or S3")
    ap.add_argument("--solver", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--out", default=None, help="markdown file; the CSV goes next to it. Default: print")
    a = ap.parse_args(argv)
    tasks = []
    for t in a.tasks.split(","):
        tasks += ALL_TASKS.get(t.strip(), [t.strip()])
    rows = [row(i) for i in load_runs(Path(a.runs_dir) if a.runs_dir else runs_dir(), tasks, a.solver)]
    md = markdown(rows) if rows else "No runs found.\n"
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
        print("wrote %s and %s (%d runs)" % (out, out.with_suffix(".csv"), len(rows)))
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
