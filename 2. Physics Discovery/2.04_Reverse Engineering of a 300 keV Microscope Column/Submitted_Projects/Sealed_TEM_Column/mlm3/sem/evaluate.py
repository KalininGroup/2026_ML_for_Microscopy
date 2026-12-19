#!/usr/bin/env python
"""Run a 3.23 or 3.24 solution as the organisers do, and score it.

    python sem_resolution_dose/evaluate.py --solution my_team/solution.py --task S1-a --seeds 3 7 12
    python sem_3d_surface/evaluate.py --solution my_team/solution.py --task S2-a --seeds 3 7 12
    python -m mlm3.sem.evaluate ...                                        # the same

The solution file defines the functions of the tasks it enters:

    solve_s1(session) -> None                                              # 3.24, S1-a ... S1-c: the last grabbed frame is scored
    solve_s2(session) -> dict(image=..., focus_wd_mm=..., height_um=...)   # 3.23, S2-a ... S2-d
    solve_s3(session, out_path) -> None                                    # 3.23, S3-a ... S3-d, writes PLY / OBJ / STL

For every seed this script opens the task's session (on the backend asked for), hands the solution a guarded view of
it, stops the solution after the wall-clock limit (score 0), and scores the result with mlm3.sem.score, the same code
the organisers use on the secret seeds. The guarded session is what the solution gets on the secret seeds too: the
SmartSEM calls on ``session.twin``, ``session.clock_s``, ``goto_region``, ``pivot_mm``, ``roi_um``, ``task``,
``seed``; no truth (``truth``, ``last_truth``, ``TwinTruth``, ``TwinLastTruth``), no ``TwinSet`` / ``TwinRandomize``,
and not the harness's internals (``session.sem``). For S1 (3.24) also no ``TwinProbe`` (it carries the hidden
astigmatism) and no auto functions (``CMD_AUTO_*``, ``CMD_FOCUS_STIG``: focus and stigmation are the task); the
instrument model (``TwinColumn``, ``AP_TWIN_*`` read-backs) and the alignments (``AP_APERTURE_ALIGN_X/Y``,
``AP_STIG_ALIGN_X/Y``) are allowed. The guard catches mistakes; the organisers also read the code.

Every seed runs in its own process, so a crash or a time-out of one seed does not stop the others; with
``--fresh-twin`` (option A) every seed also gets a newly started SEM twin, as in the final evaluation. The instrument
clock stops when the solution returns: saving its result and scoring it do not count. An LLM, if the
solution uses one, is reached through LLM_BASE_URL, LLM_MODEL and LLM_API_KEY (an OpenAI-compatible endpoint); these
are passed through unchanged.
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

S1 = ("S1-a", "S1-b", "S1-c")
S2 = ("S2-a", "S2-b", "S2-c", "S2-d")
S3 = ("S3-a", "S3-b", "S3-c", "S3-d")
BLOCKED_TWIN = ("TwinTruth", "TwinLastTruth", "TwinSet", "TwinRandomize", "sem", "_api", "_last")
BLOCKED_TWIN_S1 = BLOCKED_TWIN + ("TwinProbe",)            # 3.24: the probe with the hidden astigmatism
BLOCKED_EXEC_S1 = ("CMD_AUTO_", "CMD_FOCUS_STIG")           # 3.24: focus and stigmation from images are the task
TIME_LIMIT_S = {"S1": 1800.0, "S2": 5400.0, "S3": 5400.0}   # default wall-clock limit per seed
BLOCKED_SESSION = ("truth", "last_truth", "sem", "_t0", "stop_clock", "_clock_stopped")
SCORE_GRACE_S = 900                       # scoring after the solution (the S3 truth, the first time, takes minutes)


class _Guarded:
    """A read-through view of an object with some attributes refused."""

    def __init__(self, obj, blocked, what):
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_blocked", blocked)
        object.__setattr__(self, "_what", what)

    def __getattr__(self, name):
        if name in self._blocked:
            raise PermissionError("%s.%s is not available during evaluation (see the README, Final evaluation)"
                                  % (self._what, name))
        return getattr(self._obj, name)

    def __setattr__(self, name, value):
        if name in self._blocked or name in ("clock_s", "extra_s", "seed", "task"):
            raise PermissionError("%s.%s cannot be changed during evaluation" % (self._what, name))
        setattr(self._obj, name, value)

    def __dir__(self):
        return [n for n in dir(self._obj) if n not in self._blocked]


class _GuardedTwin(_Guarded):
    def __init__(self, twin, blocked, blocked_exec=()):
        super().__init__(twin, blocked, "twin")
        object.__setattr__(self, "_blocked_exec", tuple(blocked_exec))

    def Execute(self, cmd, *a):
        if any(str(cmd).upper().startswith(p) for p in self._blocked_exec):
            raise PermissionError("twin.Execute(%r) is not available in this task (focus and stigmate from images)" % cmd)
        return self._obj.Execute(cmd, *a)


class GuardedSession(_Guarded):
    def __init__(self, session, task=None):
        super().__init__(session, BLOCKED_SESSION, "session")
        s1 = (task or getattr(session, "task", "")) in S1
        object.__setattr__(self, "twin", _GuardedTwin(session.twin, BLOCKED_TWIN_S1 if s1 else BLOCKED_TWIN,
                                                      BLOCKED_EXEC_S1 if s1 else ()))


def load_solution(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))                     # the solution's own modules next to it
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fn_name(task):
    return "solve_s1" if task in S1 else "solve_s2" if task in S2 else "solve_s3"


def start_twin(port=8300, timeout_s=120):
    """A fresh SEM twin (EDMORE vendor/sem-twin) on the port; returns the process. Waits until it answers."""
    import socket
    import subprocess
    from .. import edmore
    sem_dir = Path(edmore.root()) / "vendor" / "sem-twin"
    p = subprocess.Popen([sys.executable, "-m", "sem_twin", "--no-browser", "--no-workbench", "--api-port", str(port),
                          "--page-port", str(port + 10)], cwd=str(sem_dir), stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if p.poll() is not None:
            raise RuntimeError("the SEM twin did not start (exit code %s)" % p.returncode)
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                time.sleep(1.0)
                return p
        except OSError:
            time.sleep(0.5)
    p.kill()
    raise RuntimeError("the SEM twin did not answer on port %d within %d s" % (port, timeout_s))


def stop_twin(p):
    import os
    import signal
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(10)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass


def run_seed(solution, task, seed, backend, out_dir, time_limit_s, allow_secret, queue, stage_errors=False):
    """Child process: open the session, run the solution, score it; put the result on the queue."""
    res = dict(task=task, seed=seed, backend=backend, score=0.0)
    try:
        from mlm3.sem import open_session
        from mlm3.sem import score as sc
        mod = load_solution(solution)
        fn = getattr(mod, _fn_name(task), None)
        if fn is None:
            raise AttributeError("%s defines no %s" % (solution, _fn_name(task)))
        s = open_session(task, seed, prefer=backend, stage_errors=stage_errors)
        res["backend"] = s.backend
        g = GuardedSession(s, task)
        queue.put(("started", time.time()))
        t0 = time.time()
        if task in S1:
            fn(g)                                            # the last grabbed frame is scored
            s.stop_clock()                                   # the instrument time ends when the solution returns
        elif task in S2:
            out = fn(g)
            s.stop_clock()
            for k in ("focus_wd_mm", "height_um"):
                if k not in (out or {}):
                    raise ValueError("solve_s2 must return a dict with image, focus_wd_mm and height_um")
            np.savez_compressed(out_dir / ("%s_seed%d.npz" % (task, seed)),
                                **{k: np.asarray(v) for k, v in out.items() if v is not None})
        else:
            out_path = out_dir / ("%s_seed%d.ply" % (task, seed))
            fn(g, str(out_path))
            s.stop_clock()
            if not out_path.exists():
                cands = [out_path.with_suffix(x) for x in (".obj", ".stl")]
                out_path = next((c for c in cands if c.exists()), None)
                if out_path is None:
                    raise FileNotFoundError("solve_s3 wrote no model to the path it was given")
        res["wall_s"] = time.time() - t0
        queue.put(("solved", time.time()))
        res["instrument_s"] = s.clock_s
        if res["wall_s"] > time_limit_s:
            res["error"] = "wall-clock limit (%.0f s) exceeded: %.0f s" % (time_limit_s, res["wall_s"])
        elif task in S1:
            res.update(sc.score_s1(s, task=task, allow=allow_secret))
        elif task in S2:
            res.update(sc.score_s2(s, out["height_um"], out["focus_wd_mm"], task=task, allow=allow_secret))
        else:
            res.update(sc.score_s3(s, str(out_path), task=task, allow=allow_secret))
    except Exception as ex:
        res["error"] = "%s: %s" % (type(ex).__name__, ex)
        res["traceback"] = traceback.format_exc()
        res["score"] = 0.0
    queue.put(("result", {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}))


def evaluate(solution, task, seeds, backend="edmore", time_limit_s=None, out_dir="eval_out", allow_secret=False,
             stage_errors=False, fresh_twin=False):
    if time_limit_s is None:
        time_limit_s = TIME_LIMIT_S[task[:2]]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")                            # a fresh process per seed (CUDA-safe)
    results = []
    for seed in seeds:
        if seed >= 1000 and not allow_secret:
            raise SystemExit("seeds >= 1000 are the organisers' (secret) seeds: use practice seeds below 1000")
        twin_proc = start_twin() if (fresh_twin and backend == "edmore") else None
        q = ctx.Queue()
        p = ctx.Process(target=run_seed, args=(solution, task, seed, backend, out_dir, time_limit_s, allow_secret, q,
                                                   stage_errors))
        p.start()
        started, solved, res = None, None, None
        deadline = time.time() + 600                          # opening the session
        while res is None and time.time() < deadline:
            try:
                kind, val = q.get(timeout=1.0)
            except Exception:
                if not p.is_alive():
                    break
                continue
            if kind == "started":
                started, deadline = val, val + time_limit_s + 5
            elif kind == "solved":
                solved, deadline = val, val + SCORE_GRACE_S
            else:
                res = val
        if res is None:
            if p.is_alive():
                p.terminate(); p.join(10)
                if p.is_alive():
                    p.kill()
            res = dict(task=task, seed=seed, backend=backend, score=0.0,
                       error="stopped: wall-clock limit (%.0f s)" % time_limit_s if started and not solved
                       else "scoring did not finish" if solved else "the process ended without a result (exit code %s)" % p.exitcode)
        p.join(5)
        if twin_proc is not None:
            stop_twin(twin_proc)
        results.append(res)
        line = "%s seed %4d: score %.4f" % (task, seed, res["score"])
        if "wall_s" in res:
            line += "  (wall %.0f s, instrument %.0f s)" % (res["wall_s"], res.get("instrument_s", float("nan")))
        if res.get("error"):
            line += "  ERROR %s" % res["error"]
        print(line, flush=True)
        if res.get("traceback"):
            print(res["traceback"], file=sys.stderr)
    mean = float(np.mean([r["score"] for r in results])) if results else 0.0
    summary = dict(solution=str(solution), task=task, seeds=list(seeds), mean_score=mean, results=results)
    (out_dir / ("%s_results.json" % task)).write_text(json.dumps(summary, indent=1, default=str))
    print("%s: mean score %.4f over %d seed(s); results in %s" % (task, mean, len(results), out_dir))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--solution", required=True, help="path to solution.py (solve_s1 / solve_s2 / solve_s3)")
    ap.add_argument("--task", required=True, choices=S1 + S2 + S3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[3])
    ap.add_argument("--backend", default="edmore", choices=("edmore", "harness"),
                    help="edmore: option A, the SEM twin on port 8300 (falls back to the harness if none runs); "
                         "harness: option B")
    ap.add_argument("--time-limit", type=float, default=None,
                    help="wall-clock limit per seed (s); default 0.5 h for S1, 1.5 h for S2 and S3")
    ap.add_argument("--stage-errors", action="store_true",
                    help="option A: the twin's calibrated stage errors and drift (as in the final evaluation of S1)")
    ap.add_argument("--out", default="eval_out", help="folder for the deliverables and results.json")
    ap.add_argument("--fresh-twin", action="store_true",
                    help="option A: start a new SEM twin for every seed (as in the final evaluation); stop any other "
                         "twin on port 8300 first")
    ap.add_argument("--allow-secret", action="store_true", help=argparse.SUPPRESS)      # organisers
    a = ap.parse_args(argv)
    evaluate(a.solution, a.task, a.seeds, a.backend, a.time_limit, a.out, a.allow_secret, a.stage_errors, a.fresh_twin)


if __name__ == "__main__":
    main()
