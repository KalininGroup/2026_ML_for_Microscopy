from __future__ import annotations

import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MLM3_Challenges"))

RESERVED = set(range(865, 877))


def seeds_of(spec):
    out = []
    for part in str(spec).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    assert not RESERVED & set(out), "reserved seeds"
    assert all(s < 1000 for s in out), "practice seeds only"
    return out


def load_solver(name):
    """A solver module by name: sem_s1/solvers first (submission, baseline), then sem_s1/experiments."""
    for pkg in ("sem_s1.solvers.", "sem_s1.experiments."):
        try:
            return importlib.import_module(pkg + name)
        except ModuleNotFoundError as ex:
            if ex.name != pkg + name:
                raise
    raise SystemExit("unknown solver %r" % name)


def task_overrides(pairs):
    """--set key=value (dots for nesting, value parsed as YAML) -> task settings for every task, or None."""
    if not pairs:
        return None
    import yaml
    from sem_s1.profile import load_tasks
    tasks = load_tasks()
    for pair in pairs:
        key, value = pair.split("=", 1)
        *path, last = key.split(".")
        for spec in tasks.values():
            d = spec
            for k in path:
                d = d[k]
            if last not in d:
                raise SystemExit("unknown setting %s" % key)
            d[last] = yaml.safe_load(value)
    return tasks


def run_one(solver_name, task, seed, instrument=None, tasks=None):
    from mlm3.sem import open_session
    from mlm3.sem.score import score_s1
    mod = load_solver(solver_name)
    s = open_session(task, seed=seed, prefer="harness")
    t0 = time.time()
    err = None
    info = {}
    try:
        kw = {"instrument": instrument} if instrument else {}
        if tasks:
            kw["tasks"] = tasks
        info = mod.solve(s.twin, task, **kw) or {}
    except Exception as ex:                      # a crash scores 0 (the last frame may not pass)
        err = "%s: %s" % (type(ex).__name__, ex)
        traceback.print_exc()
    wall = time.time() - t0
    r = score_s1(s, task)
    n_frames = sum(1 for _, w in s.sem.log if str(w).startswith("acquire"))
    r.update(seed=seed, solver=solver_name, n_frames=n_frames, wall_s=wall, error=err,
             info={k: v for k, v in info.items() if isinstance(v, (int, float, str, list, bool))})
    return r


def _run_star(args):
    return run_one(*args)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Run an S1 solver on practice seeds and score every final frame.")
    ap.add_argument("solver", help="e.g. rose_adaptive (submission), analytical_rose (baseline), rose_speed")
    ap.add_argument("tasks", help="comma-separated, e.g. S1-a,S1-b,S1-c")
    ap.add_argument("seeds", help="e.g. 0-199 or 3,7,9")
    ap.add_argument("out", help="results JSON; an existing file is resumed")
    ap.add_argument("--instrument", help="instrument profile YAML (rose_adaptive only), e.g. gemini500_real.yaml")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="override a task setting for an ablation, e.g. --set pitch_factor=2.1 "
                         "--set guard.max_focus_jump_um=0 (rose_adaptive only)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes (default 1)")
    a = ap.parse_args()
    solver, tasks, seeds, out = a.solver, a.tasks.split(","), seeds_of(a.seeds), a.out
    import inspect
    params = inspect.signature(load_solver(solver).solve).parameters
    if (a.instrument and "instrument" not in params) or (a.set and "tasks" not in params):
        raise SystemExit("%s takes no --instrument / --set (only rose_adaptive does)" % solver)
    config = dict(solver=solver, instrument=a.instrument or "default", set=sorted(a.set or []))
    rows = []
    if os.path.exists(out):
        rows = json.load(open(out))
        old = {json.dumps(r.get("config"), sort_keys=True) for r in rows}
        if old != {json.dumps(config, sort_keys=True)}:
            raise SystemExit("%s was run with other settings %s; use a new output file" % (out, sorted(old)))
    done = {(r["task"], r["seed"]) for r in rows}
    tasks_cfg = task_overrides(a.set)
    todo = [(task, seed) for task in tasks for seed in seeds if (task, seed) not in done]
    if a.jobs > 1:
        for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(a.jobs)
        results = pool.map(_run_star, [(solver, t, s, a.instrument, tasks_cfg) for t, s in todo])
    else:
        results = (run_one(solver, t, s, a.instrument, tasks_cfg) for t, s in todo)
    for r in results:
        print("%s %s seed %d pass %s score %.3f t %.1fs res %.2f nm px %.2f cnr %.1f frames %d wall %.0fs %s" % (
            solver, r["task"], r["seed"], r["passed"], r["score"], r["time_s"], r["resolution_nm"], r["pixel_nm"],
            r["cnr"], r["n_frames"], r["wall_s"], r["error"] or ""), flush=True)
        r["config"] = config
        rows.append(r)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(out, "w"), indent=1, default=float)
    if a.set:
        print("settings:", " ".join(a.set))
    summarize(rows)


def summarize(rows):
    import numpy as np
    for task in sorted({r["task"] for r in rows}):
        R = [r for r in rows if r["task"] == task]
        sc = np.array([r["score"] for r in R]); ok = np.array([r["passed"] for r in R])
        print("%s n=%d score %.3f pass %.2f time %.1f s (median) res %.2f cnr %.1f frames %.1f" % (
            task, len(R), sc.mean(), ok.mean(), np.median([r["time_s"] for r in R]),
            np.median([r["resolution_nm"] for r in R]), np.median([r["cnr"] for r in R]),
            np.mean([r["n_frames"] for r in R])))
        fails = {}
        for r in R:
            if not r["passed"]:
                k = ",".join(c for c, v in r["checks"].items() if not v) or "?"
                fails[k] = fails.get(k, 0) + 1
        if fails:
            print("   failures:", fails)
    print("overall score %.3f" % np.mean([r["score"] for r in rows]))


if __name__ == "__main__":
    main()
