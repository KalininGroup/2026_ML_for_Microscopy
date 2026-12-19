"""Exam mode of bench.eval (docs/decisions/0006): episodes run as the organisers run the final evaluation.

    python -m bench.eval --mode exam                           # solution.py on val-fast, S2, on SEM twins
    python -m bench.eval --mode exam --tasks S2-a --seeds 800,802 --workers 2

What is the same as the organisers' sem_3d_surface/evaluate.py: it is their code. Each episode calls their
``run_seed``, which opens the session on the SEM twin (option A), hands our solution.py their guarded session (no
truth, TwinProbe and TwinColumn allowed), saves the deliverables and scores them with mlm3.sem.score. On the twin the
instrument clock is wall time, with every grab counted at its scan time, so our computation costs score here.

What we add: several twins at once (one per worker, own ports; evaluate.py uses one twin on port 8300, so the only
change to their code path is the port open_session connects to), the seed split and the summary of bench.eval, a hard
stop after the wall-clock limit, and a check that the session really ran on the twin (evaluate.py quietly falls back
to the harness when no twin answers). The seeds of one worker run one after the other on the same twin process, as
theirs do. No InstrumentProxy and no frame saving during the solve: they would cost wall time, which is score here.
Only the grabs are counted.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .env import REPO_ROOT, mlm3
from .run import PRACTICE_SEED_LIMIT, list_files, now_iso, read_run, split_of, write_run

LABEL = "exam"                     # the "solver" part of exam run ids and folders: runs/<task>/exam/<time>_seed<N>/
TIME_LIMIT_S = 5400.0              # the organisers' wall-clock limit per seed
OPEN_S, SCORE_S = 600.0, 900.0     # evaluate.py: time to open a session, grace time for scoring
PEAK_GB = 5.0                      # one worker: a twin rendering a 2048 x 1536 paper frame plus the solver's stack
TWIN_START_S = 120.0
SCORE_KEYS = ("task", "backend", "score", "in_focus_fraction", "height_rms_nm", "time_s", "aperture_um",
              "precision", "recall", "f_score")


# ------------------------------------------------------------------------------------------- the organisers' code
def mlm3_root() -> Path:
    return Path(mlm3().__file__).resolve().parents[2]


def load_evaluate():
    """The organisers' sem_3d_surface/evaluate.py, imported from the MLM3_Challenges checkout in use."""
    path = mlm3_root() / "sem_3d_surface" / "evaluate.py"
    if not path.is_file():
        raise FileNotFoundError("%s not found: update MLM3_Challenges to a version with evaluate.py" % path)
    spec = importlib.util.spec_from_file_location("organisers_evaluate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def solution_solvers(path) -> dict:
    """Which solver the hand-in uses per family, read from the source without importing it: the first
    ``_solver("<name>")`` call in solve_s2 / solve_s3, else the first module it imports (e.g. acquisition.run_s3),
    else "solution.py"."""
    out = {}
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {"S2": "solution.py", "S3": "solution.py"}
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fam, fn in (("S2", "solve_s2"), ("S3", "solve_s3")):
        node, name = funcs.get(fn), None
        for sub in (ast.walk(node) if node else ()):
            if (isinstance(sub, ast.Call) and getattr(sub.func, "id", None) == "_solver" and sub.args
                    and isinstance(sub.args[0], ast.Constant)):
                name = str(sub.args[0].value)
                break
            if name is None and isinstance(sub, ast.ImportFrom) and sub.module:
                name = "%s.%s" % (sub.module, sub.names[0].name)
        if node is not None:
            out[fam] = name or "solution.py"
    return out


def solution_solver_for_task(path, task) -> str:
    """The solver the hand-in runs for one task: its module-level table (S2_SOLVERS = {"S2-a": "...", ...},
    S3_SOLVER = "..."), read from the source without importing it, else solution_solvers for the task's family."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return "solution.py"
    for n in tree.body:
        if not (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)):
            continue
        var = n.targets[0].id
        if var == task[:2] + "_SOLVERS" and isinstance(n.value, ast.Dict):
            for k, v in zip(n.value.keys, n.value.values):
                if isinstance(k, ast.Constant) and k.value == task and isinstance(v, ast.Constant):
                    return str(v.value)
        if var == task[:2] + "_SOLVER" and isinstance(n.value, ast.Constant):
            return str(n.value.value)
    return solution_solvers(path).get(task[:2], "solution.py")


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


# ------------------------------------------------------------------------------------------- twins
def port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def free_ports(n: int, start: int = 18300, step: int = 20) -> list:
    """n API ports, each with its page port (+10) free."""
    out, p = [], start
    while len(out) < n and p < 60000:
        if port_free(p) and port_free(p + 10):
            out.append(p)
        p += step
    return out


class Twin:
    """One SEM twin process (EDMORE vendor/sem-twin), headless, on its own ports."""

    def __init__(self, port: int, threads: int, log_dir: Path):
        self.port, self.threads, self.log_dir, self.proc = port, threads, Path(log_dir), None

    def start(self):
        from .eval import THREAD_VARS
        mlm3()
        edmore = Path(os.environ["EDMORE"])
        env = dict(os.environ, **{k: str(self.threads) for k in THREAD_VARS})
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / ("twin_%d.log" % self.port), "a")
        self.proc = subprocess.Popen([sys.executable, "-m", "sem_twin", "--host", "127.0.0.1", "--api-port",
                                      str(self.port), "--page-port", str(self.port + 10), "--no-workbench",
                                      "--no-browser"], cwd=edmore / "vendor" / "sem-twin", env=env, stdout=log,
                                     stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < TWIN_START_S:
            if self.proc.poll() is not None:
                raise RuntimeError("twin on port %d exited (code %s), see %s"
                                   % (self.port, self.proc.returncode, log.name))
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.port)) == 0:
                    return self
            time.sleep(0.5)
        self.stop()
        raise RuntimeError("twin on port %d did not answer within %.0f s" % (self.port, TWIN_START_S))

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)


# ------------------------------------------------------------------------------------------- one episode
def prepare_exam_run(solution, task, seed, root: Path, allow_reserved=False, time_limit_s=TIME_LIMIT_S) -> Path:
    if not 0 <= int(seed) < PRACTICE_SEED_LIMIT:
        raise ValueError("seed %s is not a practice seed (0 to %d)" % (seed, PRACTICE_SEED_LIMIT - 1))
    if split_of(seed) == "reserved" and not allow_reserved:
        raise ValueError("seed %s is reserved (900 to 999, docs/decisions/0005): pass allow_reserved to use it" % seed)
    solution = Path(solution).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for k in range(100):
        st = stamp if k == 0 else "%s-%d" % (stamp, k)
        d = Path(root) / task / LABEL / ("%s_seed%d" % (st, int(seed)))
        try:
            d.mkdir(parents=True)
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("could not make a run folder")
    from .run import git_commit
    info = {"run_id": "%s_%s_%s_seed%d" % (st, task, LABEL, int(seed)), "solver": LABEL, "mode": "exam",
            "task": task, "seed": int(seed), "split": split_of(seed), "solution": str(solution),
            "solution_sha": file_sha(solution), "params": solution_solvers(solution),
            "hand_in_solver": solution_solver_for_task(solution, task), "backend": "edmore",
            "time_limit_s": float(time_limit_s), "git_commit": git_commit(), "status": "queued", "error": None,
            "created": now_iso(), "started": None, "finished": None, "instrument_time_s": None,
            "wall_time_s": None, "solve_wall_s": None, "n_frames": 0, "score": None, "files": []}
    write_run(d, info)
    return d


class _Queue:
    """Stands in for the multiprocessing queue run_seed reports to."""

    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


def execute_exam(run_dir, port: int) -> dict:
    """Child process: one episode through the organisers' run_seed on the twin at `port`."""
    run_dir = Path(run_dir)
    info = read_run(run_dir)
    info.update(status="running", started=now_iso(), error=None, twin_port=int(port))
    write_run(run_dir, info)
    t0 = time.time()
    seen = {}
    try:
        ev = load_evaluate()
        import mlm3.sem as sem
        original = sem.open_session

        def open_on_port(task, seed=3, prefer="edmore", **kw):
            kw.setdefault("port", int(port))
            s = original(task, seed, prefer=prefer, **kw)
            seen["session"] = s
            grab = s.twin.Grab                              # count the grabs; nothing else is touched

            def counted(*a):
                seen["grabs"] = seen.get("grabs", 0) + 1
                return grab(*a)
            s.twin.Grab = counted
            return s

        sem.open_session = open_on_port
        q = _Queue()
        out_dir = run_dir / "result"
        out_dir.mkdir(exist_ok=True)
        ev.run_seed(info["solution"], info["task"], int(info["seed"]), "edmore", out_dir,
                    float(info["time_limit_s"]), False, q)
        res = next((v for k, v in reversed(q.items) if k == "result"), None)
        if res is None:
            raise RuntimeError("run_seed gave no result")
        (run_dir / "exam_result.json").write_text(json.dumps(res, indent=2, default=str))
        if res.get("traceback"):
            (run_dir / "error.txt").write_text(res["traceback"], encoding="utf-8")
        info["score"] = {k: res[k] for k in SCORE_KEYS if k in res}
        info["instrument_time_s"] = res.get("instrument_s", res.get("time_s"))
        info["solve_wall_s"] = res.get("wall_s")
        if res.get("backend") != "edmore":
            info.update(status="failed", error="ran on %s, not on the twin (no twin on port %d?)"
                        % (res.get("backend"), port))
        elif res.get("error"):
            info.update(status="failed", error=res["error"])
        else:
            info["status"] = "done"
    except Exception as e:
        info.update(status="failed", error="%s: %s" % (type(e).__name__, e))
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        s = seen.get("session")
        info["n_frames"] = int(seen.get("grabs", 0))
        if s is not None:
            info["grab_clock_adjust_s"] = round(float(getattr(s.twin, "extra_s", 0.0)), 3)
        info["wall_time_s"] = round(time.time() - t0, 3)
        info["finished"] = now_iso()
        info["files"] = list_files(run_dir)
        write_run(run_dir, info)
    return info


# ------------------------------------------------------------------------------------------- the batch
def _spawn(d: Path, port: int, threads: int):
    from .eval import THREAD_VARS
    env = dict(os.environ, **{k: str(threads) for k in THREAD_VARS})
    return subprocess.Popen([sys.executable, "-m", "bench.eval", "--execute-exam", str(d), "--port", str(port)],
                            cwd=REPO_ROOT, env=env, stdout=open(Path(d) / "process.log", "w"),
                            stderr=subprocess.STDOUT)


def _fail(d: Path, error: str):
    info = read_run(d) or {}
    info.update(status="failed", error=error, finished=now_iso(), files=list_files(d))
    write_run(d, info)


def run_exam_batch(run_dirs: list, workers: int, threads: int, log_dir: Path, log=print) -> None:
    """One twin per worker; each worker plays its episodes one after the other on its twin. An episode that runs
    past the organisers' limits is stopped and scores 0. A twin that dies is restarted before the next episode, and
    the episode it was serving is played again once (that is our infrastructure, not the solution)."""
    queue = [Path(d) for d in run_dirs]
    ports = free_ports(workers)
    twins = [Twin(p, threads, log_dir).start() for p in ports]
    log("%d twins up on ports %s" % (len(twins), ", ".join(map(str, ports))))
    slots = {i: None for i in range(len(twins))}          # slot -> (process, run dir, deadline, retried)
    retried = set()
    try:
        while queue or any(slots.values()):
            for i, job in slots.items():
                if job is None and queue:
                    d = queue.pop(0)
                    if not twins[i].alive():
                        twins[i] = Twin(ports[i], threads, log_dir).start()
                    limit = float((read_run(d) or {}).get("time_limit_s") or TIME_LIMIT_S)
                    slots[i] = (_spawn(d, ports[i], threads), d, time.time() + OPEN_S + limit + 5 + SCORE_S)
            time.sleep(1.0)
            for i, job in list(slots.items()):
                if job is None:
                    continue
                p, d, deadline = job
                if p.poll() is None and time.time() > deadline:
                    p.kill()
                    p.wait(10)
                    _fail(d, "stopped: past the wall-clock limit")
                    slots[i] = None
                    log("  stopped %s (limit)" % d.name)
                    twins[i].stop()                         # the twin may be mid-frame: start a clean one
                    continue
                if p.poll() is None:
                    continue
                slots[i] = None
                info = read_run(d) or {}
                if info.get("status") in ("queued", "running"):
                    if not twins[i].alive() and d not in retried:
                        retried.add(d)
                        queue.insert(0, d)
                        log("  twin on port %d died during %s: restart and retry" % (ports[i], d.name))
                        continue
                    _fail(d, "the process ended without a result (exit code %s)" % p.returncode)
                    info = read_run(d)
                sc = (info.get("score") or {}).get("score")
                log("  %s %s seed %s on twin %d: score %s, instrument %s s, wall %s s%s"
                    % (info.get("status"), info.get("task"), info.get("seed"), ports[i], sc,
                       info.get("instrument_time_s"), info.get("wall_time_s"),
                       ("  error: " + info["error"]) if info.get("error") else ""))
    finally:
        for t in twins:
            t.stop()
