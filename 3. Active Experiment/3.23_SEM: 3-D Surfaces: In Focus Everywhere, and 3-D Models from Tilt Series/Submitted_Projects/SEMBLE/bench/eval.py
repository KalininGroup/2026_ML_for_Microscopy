"""The standard evaluation of a solver (docs/decisions/0005): every task of a family on a fixed seed set, in
parallel, one summary.

    python -m bench.eval --solver s2_subframe_fit                       # S2 on val-fast (10 seeds x 4 tasks)
    python -m bench.eval --solver my_solver --params '{"lam": 40}' --baseline runs/evals/<earlier eval>
    python -m bench.eval --solver my_solver --seeds test                # final numbers only, rarely
    python -m bench.eval --mode exam                                    # solution.py on SEM twins, as the organisers
                                                                        # run it (bench/exam.py, docs/decisions/0006)

Each episode runs in its own process (``python -m bench.eval --execute <run folder>``), so a crash or an
out-of-memory kill loses one episode, not the batch. Such an episode is run once more at the end. Long tasks start
first (S2-d, S2-c, ...), so the batch ends close to (sum of episode times) / workers.

Output: ``runs/evals/<UTC time>_<solver>_<seeds>/`` (or under $BENCH_RUNS_DIR) with summary.json and summary.md.
The run records themselves go to the usual place under the runs folder.

Scoring rules: a failed episode scores 0 (as it would on the organisers' seeds). The S2 (or S3) score is the mean
of the four task means, as in the challenge. With --baseline, the difference to an earlier evaluation is paired: the
same task and seed in both, mean and standard error of the per-episode difference.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .run import (SEED_SETS, execute_run, now_iso, parse_seeds, parse_tasks, prepare_run, read_run,
                  runs_dir, split_of)

# Queue order, longest episodes first (ranks from the wall times of the current solvers, not seconds)
ORDER = {"S2-d": 4, "S2-c": 3, "S2-b": 2, "S2-a": 1, "S3-c": 8, "S3-b": 7, "S3-a": 6, "S3-d": 5}
PEAK_GB = 3.5             # peak memory of one S2 episode on paper (S2-c/S2-d frame: about 3.2 GB), plus margin
KEEP_GB = 2.0             # memory left for the system
CORES_PER_EPISODE = 8     # cores reserved per episode when choosing the default number of workers
THREADS = 4               # threads per episode. Without a limit numba, OpenMP and BLAS each start one thread per core
                          # in every process (about 800 threads per process on a 192-core machine). Results are
                          # bit-identical with 2, 8 or unlimited threads (checked on S2-a seed 3).
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def total_ram_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return None


def default_workers(peak_gb: float = PEAK_GB, cores: int = CORES_PER_EPISODE) -> int:
    """min((RAM - 2 GB) / 3.5 GB, CPUs / 8), at least 1. On a laptop or a small server memory is the limit; on a big
    shared machine this leaves half of the cores to others (THREADS = 4 per episode)."""
    ram = total_ram_gb()
    by_ram = int((ram - KEEP_GB) // peak_gb) if ram else 1
    return max(1, min(by_ram, (os.cpu_count() or 1) // cores))


# ------------------------------------------------------------------------------------------- statistics
def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _se(xs):
    if len(xs) < 2:
        return None
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def episode_score(info: dict) -> float:
    """The score of one episode; a failed or missing episode counts as 0."""
    if info.get("status") != "done":
        return 0.0
    return float((info.get("score") or {}).get("score") or 0.0)


def summarize(infos: list, tasks: list, seeds: list) -> dict:
    """Per task: mean, standard error, min, the score factors, times. Family score: mean of the task means."""
    by = {(i["task"], int(i["seed"])): i for i in infos}
    per_task, family = {}, {}
    for task in tasks:
        eps = [by.get((task, s), {}) for s in seeds]
        sc = [episode_score(e) for e in eps]
        done = [e for e in eps if e.get("status") == "done"]
        fac = lambda k: _mean([float(e["score"][k]) for e in done if e["score"].get(k) is not None])  # noqa: E731
        per_task[task] = {
            "n": len(seeds), "failed": len(seeds) - len(done), "mean": _mean(sc), "se": _se(sc), "min": min(sc),
            "in_focus_fraction": fac("in_focus_fraction"), "height_rms_nm": fac("height_rms_nm"),
            "f_score": fac("f_score"),
            "instrument_time_s": _mean([float(e["instrument_time_s"]) for e in done if e.get("instrument_time_s")]),
            "wall_time_s": _mean([float(e["wall_time_s"]) for e in eps if e.get("wall_time_s")]),
            "n_frames": _mean([float(e["n_frames"]) for e in done if e.get("n_frames") is not None])}
        family.setdefault(task.split("-")[0], []).append(per_task[task]["mean"])
    return {"tasks": per_task, "family": {f: _mean(v) for f, v in family.items()},
            "episodes": {"%s/%d" % k: episode_score(v) for k, v in sorted(by.items())}}


def paired(summary: dict, baseline: dict) -> dict:
    """Per task and per family: mean and standard error of (this - baseline) over the episodes both have."""
    out = {}
    a, b = summary["episodes"], baseline["episodes"]
    common = sorted(set(a) & set(b))
    for task in sorted({k.split("/")[0] for k in common}):
        d = [a[k] - b[k] for k in common if k.startswith(task + "/")]
        out[task] = {"n": len(d), "diff": _mean(d), "se": _se(d)}
    for fam in sorted({t.split("-")[0] for t in out}):
        ts = [t for t in out if t.startswith(fam + "-")]
        seeds = {k.split("/")[1] for k in common if k.split("/")[0] in ts}
        # family difference per seed: mean over its tasks, so the tasks of one specimen are not counted as independent
        per_seed = [_mean([a[t + "/" + s] - b[t + "/" + s] for t in ts if t + "/" + s in a and t + "/" + s in b])
                    for s in sorted(seeds)]
        out[fam] = {"n": len(per_seed), "diff": _mean(per_seed), "se": _se(per_seed)}
    return out


def markdown(meta: dict, summary: dict, diff: dict | None) -> str:
    f = lambda x, nd=4: "" if x is None else ("%.*f" % (nd, x))  # noqa: E731
    lines = ["# Evaluation: %s on %s" % (meta["solver"], meta["seeds_name"]), "",
             "Commit %s, %d episodes, %d workers x %s threads, batch wall time %.0f s. Params: `%s`" % (
                 meta["git_commit"], meta["n_episodes"], meta["workers"], meta.get("threads"), meta["batch_wall_s"],
                 json.dumps(meta["params"], sort_keys=True)), ""]
    for fam, v in summary["family"].items():
        lines.append("**%s score (mean of the task means): %s**" % (fam, f(v)))
    lines += ["", "| Task | Mean | SE | Min | Failed | In focus | Height RMS (nm) | F | Instrument time (s) | Frames"
              " | Wall per episode (s) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, r in summary["tasks"].items():
        lines.append("| %s | %s | %s | %s | %d/%d | %s | %s | %s | %s | %s | %s |" % (
            t, f(r["mean"]), f(r["se"]), f(r["min"]), r["failed"], r["n"], f(r["in_focus_fraction"], 3),
            f(r["height_rms_nm"], 0), f(r["f_score"], 3), f(r["instrument_time_s"], 1), f(r["n_frames"], 1),
            f(r["wall_time_s"], 0)))
    if diff:
        lines += ["", "## Paired difference to the baseline (%s)" % meta.get("baseline"), "",
                  "| Task or family | Episodes or seeds | Difference | SE |", "|---|---|---|---|"]
        for k, r in diff.items():
            lines.append("| %s | %d | %s | %s |" % (k, r["n"], f(r["diff"]), f(r["se"])))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------- running
def _spawn(d: Path, mode="w", threads=THREADS):
    """Play one prepared run folder in a child process with a limited number of threads. Its stderr goes to
    process.log in the folder."""
    env = dict(os.environ, **{k: str(threads) for k in THREAD_VARS})
    return subprocess.Popen([sys.executable, "-m", "bench.eval", "--execute", str(d)], env=env,
                            stdout=subprocess.DEVNULL, stderr=open(Path(d) / "process.log", mode))


def _unfinished(d: Path) -> bool:
    return (read_run(d) or {}).get("status") in ("queued", "running")


def _log_done(d: Path, log, note=""):
    i = read_run(d) or {}
    log("  %s %s seed %s, score %s, wall %s s%s" % (i.get("status"), i.get("task"), i.get("seed"),
                                                    (i.get("score") or {}).get("score"), i.get("wall_time_s"), note))


def run_batch(run_dirs: list, workers: int, log=print, threads=THREADS) -> None:
    """Execute each prepared run folder in its own process, at most `workers` at a time. A process that dies
    without finishing its run (out-of-memory kill, segfault) gets one more try at the end, alone. If that dies too,
    the run is recorded as failed."""
    queue, running, killed = [Path(d) for d in run_dirs], {}, []
    while queue or running:
        while queue and len(running) < workers:
            d = queue.pop(0)
            running[_spawn(d, threads=threads)] = d
        time.sleep(0.5)
        for p in [p for p in running if p.poll() is not None]:
            d = running.pop(p)
            if _unfinished(d):
                log("  process died (exit %s): %s, will retry alone" % (p.returncode, d.name))
                killed.append(d)
            else:
                _log_done(d, log)
    for d in killed:
        p = _spawn(d, "a", threads)
        p.wait()
        if _unfinished(d):
            info = read_run(d)
            info.update(status="failed", finished=now_iso(),
                        error="process died twice (exit %s), out of memory?" % p.returncode)
            (d / "run.json").write_text(json.dumps(info, indent=2))
        _log_done(d, log, " (retry)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.eval", description=__doc__.split("\n")[0])
    ap.add_argument("--execute", help=argparse.SUPPRESS)     # internal: play one prepared run folder
    ap.add_argument("--execute-exam", help=argparse.SUPPRESS)  # internal: one exam episode
    ap.add_argument("--port", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--mode", default="proxy", choices=("proxy", "exam"),
                    help="proxy: a solver on the harness through the bench's instrument proxy (default, fast). "
                         "exam: solution.py on SEM twins through the organisers' evaluate.py (docs/decisions/0006)")
    ap.add_argument("--solution", default=None, help="exam mode: the solution file (default: solution.py of the repo)")
    ap.add_argument("--time-limit", type=float, default=5400.0, help="exam mode: wall-clock limit per seed (s)")
    ap.add_argument("--solver")
    ap.add_argument("--tasks", default="S2", help="family (S2, S3) or a comma list; default S2")
    ap.add_argument("--seeds", default="val-fast", help="%s or a comma list; default val-fast"
                    % ", ".join(SEED_SETS))
    ap.add_argument("--params", default="{}", help="JSON object of solver parameters")
    ap.add_argument("--workers", type=int, default=None, help="parallel episodes; default from RAM (%.1f GB each)"
                    % PEAK_GB)
    ap.add_argument("--threads", type=int, default=THREADS, help="threads per episode (default %d)" % THREADS)
    ap.add_argument("--baseline", help="folder (or summary.json) of an earlier evaluation, for a paired difference")
    ap.add_argument("--runs-dir", default=None, help="default: runs/ in the repo or $BENCH_RUNS_DIR")
    ap.add_argument("--allow-reserved", action="store_true", help="allow the reserved seeds 900 to 999")
    a = ap.parse_args(argv)
    if a.execute:
        execute_run(Path(a.execute))
        return 0
    if a.execute_exam:
        from .exam import execute_exam
        execute_exam(Path(a.execute_exam), a.port)
        return 0
    if a.mode == "exam":
        return main_exam(a)
    if not a.solver:
        ap.error("--solver is needed")
    params = json.loads(a.params)
    if not isinstance(params, dict):
        ap.error("--params must be a JSON object")
    root = Path(a.runs_dir) if a.runs_dir else runs_dir()
    tasks, seeds = parse_tasks(a.tasks), parse_seeds(a.seeds)
    if {split_of(s) for s in seeds} & {"test"}:
        print("note: test seeds. Report these numbers, do not tune on them (docs/decisions/0005).")
    workers = a.workers or default_workers()
    order = sorted(((t, s) for t in tasks for s in seeds), key=lambda ts: (-ORDER.get(ts[0], 0), ts[1]))
    run_dirs = [prepare_run(a.solver, t, s, params, "harness", root, a.allow_reserved) for t, s in order]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = root / "evals" / ("%s_%s_%s" % (stamp, a.solver, a.seeds if a.seeds in SEED_SETS else "custom"))
    out.mkdir(parents=True)
    print("%d episodes, %d workers -> %s" % (len(run_dirs), workers, out), flush=True)
    t0 = time.time()
    run_batch(run_dirs, workers, log=lambda m: print(m, flush=True), threads=a.threads)
    infos = [read_run(d) or {} for d in run_dirs]
    summary = summarize(infos, tasks, seeds)
    meta = {"solver": a.solver, "params": (infos[0] or {}).get("params", params), "tasks": tasks, "seeds": seeds,
            "seeds_name": a.seeds, "workers": workers, "threads": a.threads, "n_episodes": len(run_dirs),
            "batch_wall_s": round(time.time() - t0, 1), "git_commit": (infos[0] or {}).get("git_commit"),
            "created": now_iso(), "run_ids": [i.get("run_id") for i in infos]}
    return _finish(out, meta, summary, a.baseline)


def _finish(out: Path, meta: dict, summary: dict, baseline: str | None) -> int:
    diff = None
    if baseline:
        b = Path(baseline)
        base = json.loads(((b / "summary.json") if b.is_dir() else b).read_text())
        diff = paired(summary, base["summary"])
        meta["baseline"] = str(baseline)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary, "paired": diff}, indent=2))
    md = markdown(meta, summary, diff)
    (out / "summary.md").write_text(md)
    print("\n" + md)
    return 0 if all(r["failed"] == 0 for r in summary["tasks"].values()) else 1


def main_exam(a) -> int:
    """Exam mode: solution.py through the organisers' evaluate.py on one SEM twin per worker (bench/exam.py)."""
    from . import exam
    from .env import REPO_ROOT
    solution = Path(a.solution or REPO_ROOT / "solution.py").resolve()
    if not solution.is_file():
        raise SystemExit("no solution file at %s" % solution)
    root = Path(a.runs_dir) if a.runs_dir else runs_dir()
    tasks, seeds = parse_tasks(a.tasks), parse_seeds(a.seeds)
    if {split_of(s) for s in seeds} & {"test"}:
        print("note: test seeds. Report these numbers, do not tune on them (docs/decisions/0005).")
    workers = a.workers or default_workers(exam.PEAK_GB, 2 * CORES_PER_EPISODE)
    order = sorted(((t, s) for t in tasks for s in seeds), key=lambda ts: (-ORDER.get(ts[0], 0), ts[1]))
    run_dirs = [exam.prepare_exam_run(solution, t, s, root, a.allow_reserved, a.time_limit) for t, s in order]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = root / "evals" / ("%s_exam_%s" % (stamp, a.seeds if a.seeds in SEED_SETS else "custom"))
    out.mkdir(parents=True)
    print("exam: %s, %d episodes, %d workers (one twin each) x %d threads -> %s"
          % (solution.name, len(run_dirs), workers, a.threads, out), flush=True)
    t0 = time.time()
    exam.run_exam_batch(run_dirs, workers, a.threads, out, log=lambda m: print(m, flush=True))
    infos = [read_run(d) or {} for d in run_dirs]
    summary = summarize(infos, tasks, seeds)
    solvers = exam.solution_solvers(solution)
    meta = {"solver": "exam: %s (%s)" % (solution.name, ", ".join("%s: %s" % kv for kv in sorted(solvers.items()))),
            "mode": "exam", "solution": str(solution), "solution_sha": exam.file_sha(solution),
            "mlm3_root": str(exam.mlm3_root()), "params": solvers, "tasks": tasks,
            "seeds": seeds, "seeds_name": a.seeds, "workers": workers, "threads": a.threads,
            "n_episodes": len(run_dirs), "batch_wall_s": round(time.time() - t0, 1),
            "git_commit": (infos[0] or {}).get("git_commit"), "created": now_iso(),
            "run_ids": [i.get("run_id") for i in infos]}
    return _finish(out, meta, summary, a.baseline)


if __name__ == "__main__":
    sys.exit(main())
