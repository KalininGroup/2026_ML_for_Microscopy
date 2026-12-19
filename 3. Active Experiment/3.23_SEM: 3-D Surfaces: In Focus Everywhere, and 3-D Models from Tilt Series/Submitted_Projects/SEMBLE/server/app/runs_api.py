"""Bench routes (docs/decisions/0003, section 5): list solvers, start a run, list runs, read a run and its files.

Additive: a separate router, no change to the job endpoints. Runs go through their own worker pool of width one, so a
long run never blocks uploaded jobs (the job pool) and a second start waits as `queued`. At most BENCH_MAX_ACTIVE_RUNS
runs may be queued or running at once (default 5): more starts are answered with 429."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from . import config, files, maps

router = APIRouter()
MAX_ACTIVE_RUNS = int(os.environ.get("BENCH_MAX_ACTIVE_RUNS", "5"))
STALE_AFTER_S = 2 * 3600    # a queued or running record older than this is not counted (a crash left it behind)
_pool_lock = threading.Lock()


def _bench():
    root = str(config.REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from bench import registry, report, run
    return registry, report, run


def pool_width() -> int:
    """How many runs may play at once: one per twin the app may use (bench/backends.ports), at least one."""
    _bench()
    from bench import backends
    return max(1, len(backends.ports()))


def bench_pool(app) -> ProcessPoolExecutor:
    """The bench's own pool, one process per microscope. Made on first use."""
    with _pool_lock:
        if getattr(app.state, "bench_pool", None) is None:
            app.state.bench_pool = ProcessPoolExecutor(max_workers=pool_width())
        return app.state.bench_pool


def shutdown_bench_pool(app) -> None:
    pool = getattr(app.state, "bench_pool", None)
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)
        app.state.bench_pool = None


def recover_interrupted() -> int:
    """At startup no run can still be alive: mark every queued or running record as failed. Returns how many."""
    _, report, run = _bench()
    n = 0
    for info in report.load_runs(run.runs_dir(), None, None):
        if info.get("status") in ("queued", "running"):
            d = run.run_dir_of(info["run_id"])
            if d is None:
                continue
            info.update(status="failed", error="interrupted by a server restart", finished=run.now_iso())
            run.write_run(d, info)
            n += 1
    return n


def active_runs() -> int:
    """Runs that are queued or running and recent enough to be real."""
    _, report, run = _bench()
    now = datetime.now(timezone.utc)
    n = 0
    for info in report.load_runs(run.runs_dir(), None, None):
        if info.get("status") not in ("queued", "running"):
            continue
        try:
            age = (now - datetime.fromisoformat(info["created"])).total_seconds()
        except (KeyError, TypeError, ValueError):
            age = 0.0
        n += age < STALE_AFTER_S
    return n


@contextmanager
def _exclusive_lock(f):
    """Hold an exclusive lock on the open file `f` until the block ends. fcntl exists only on Linux and macOS;
    on Windows lock the file's first byte with msvcrt, retrying until the other run lets go."""
    if os.name == "nt":
        import msvcrt
        while True:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)   # LK_LOCK itself gives up after about 10 s
                break
            except OSError:
                time.sleep(1.0)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def run_job(run_dir: str) -> None:
    """Worker-process entry: wait for the run's microscope, then play the episode. An acquisition on a twin holds
    the lock of that twin, so two twins run side by side; runs on the harness share one lock, as before."""
    _, _, run = _bench()
    port = ((run.read_run(Path(run_dir)) or {}).get("microscope") or {}).get("port")
    lock = Path(run.runs_dir()) / (".bench.%d.lock" % int(port) if port else ".bench.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as f, _exclusive_lock(f):
        run.execute_run(run_dir)


def mark_failed_on_crash(run_dir: str):
    """A done-callback for the submitted future. execute_run records solver errors itself, but a crash before or
    around it (an import error in the worker, a killed process) only reaches the future: without this the run
    would stay `queued` for ever. Marks a still-unfinished run as failed with the exception text."""
    def callback(fut):
        if fut.cancelled():
            return                                  # pool shut down: recover_interrupted() handles it at startup
        exc = fut.exception()
        if exc is None:
            return
        try:
            _, _, run = _bench()
            info = run.read_run(Path(run_dir))
            if info is not None and info.get("status") in ("queued", "running"):
                info.update(status="failed", error="bench worker crashed: %s: %s" % (type(exc).__name__, exc),
                            finished=run.now_iso())
                run.write_run(Path(run_dir), info)
        except Exception:                           # a callback must never raise into the pool's thread
            pass
    return callback


class StartRequest(BaseModel):
    solver: str | None = None        # only the task's preset solver is accepted; None means that one
    task: str
    seed: int = Field(3, ge=0)
    params: dict = {}


def _err(code, msg):
    return HTTPException(status_code=code, detail=msg)


@router.get("/api/solvers")
def solvers():
    """The solvers a run can use: the preset default of each task (presets.json), no others."""
    from .sem_api import load_presets          # lazy: sem_api imports this module
    registry, _, _ = _bench()
    locked = {p["solver"] for stage in load_presets().values() for p in stage.values()}
    return {"solvers": [registry.describe(n) for n in registry.names() if n in locked]}


@router.post("/api/runs/start")
def start(req: StartRequest, request: Request):
    registry, _, run = _bench()
    if active_runs() >= MAX_ACTIVE_RUNS:
        raise _err(429, "%d runs are already queued or running (the limit is %d). Wait for one to finish."
                   % (active_runs(), MAX_ACTIVE_RUNS))
    from .sem_api import locked_solver
    try:
        d = run.prepare_run(locked_solver(req.task, req.solver), req.task, req.seed, req.params)
    except ValueError as e:
        raise _err(400, str(e))
    fut = bench_pool(request.app).submit(run_job, str(d))
    fut.add_done_callback(mark_failed_on_crash(str(d)))
    return {"run_id": run.read_run(d)["run_id"]}


def _summary(info):
    keys = ("run_id", "task", "seed", "solver", "status", "score", "instrument_time_s", "wall_time_s", "cost",
            "created", "params", "backend", "source")
    return {k: info.get(k) for k in keys}


@router.get("/api/runs")
def list_runs(task: str | None = None, solver: str | None = None):
    _, report, run = _bench()
    runs = report.load_runs(run.runs_dir(), [task] if task else None, solver)
    runs.sort(key=lambda i: i.get("created") or "", reverse=True)
    return {"runs": [_summary(i) for i in runs]}


def _dir(run_id):
    _, _, run = _bench()
    d = run.run_dir_of(run_id)
    info = run.read_run(d) if d else None
    if info is None:
        raise _err(404, f"unknown run: {run_id}")
    return d, info


@router.get("/api/runs/{run_id}")
def get_run(run_id: str):
    d, info = _dir(run_id)
    if info.get("status") in ("queued", "running"):               # live: frames so far, the step, the clock
        try:
            info = {**info, "progress": json.loads((d / "progress.json").read_text(encoding="utf-8"))}
        except (OSError, ValueError):
            pass
        info["cancel_requested"] = (d / "cancel").exists()
    if info.get("status") == "done" and str(info.get("task", "")).startswith("S2"):
        res = d / "result"
        have = info.get("color_ranges") or {}
        add = {}
        if "height_um" not in have:                                   # runs made before the range was stored
            add["height_um"] = maps.range_of(res / "height_um.npy", 4)
        add["wd_mm"] = maps.range_of(res / "focus_wd_mm.npy", 6)
        add["wd_levels"] = _levels(res / "focus_wd_mm.npy", maps.frame_wds_of_run(d))
        add = {k: v for k, v in add.items() if v}
        if add:
            info = {**info, "color_ranges": {**have, **add}}
    return info


def _levels(path: Path, all_wds=None):
    try:
        return maps.wd_legend(path, all_wds) if path.is_file() else None
    except (OSError, ValueError):
        return None


@router.get("/api/runs/{run_id}/wd_preview.png")
def run_wd_preview(run_id: str, request: Request):
    d, _ = _dir(run_id)
    png = maps.wd_preview_png(d / "result", maps.frame_wds_of_run(d))
    if png is None:
        raise _err(404, "this run has no working-distance map")
    return files.send(request, png, {"Cache-Control": "no-cache"})


@router.get("/api/runs/{run_id}/pixel")
def run_pixel(run_id: str, x: int, y: int):
    d, _ = _dir(run_id)
    try:
        v = maps.pixel(d / "result", x, y)
    except OSError:
        raise _err(404, "this run has no height map")
    if v is None:
        raise _err(400, "that pixel is outside the map")
    return v


@router.get("/api/runs/{run_id}/files/{path:path}")
def run_file(run_id: str, path: str, request: Request):
    d, info = _dir(run_id)
    if path == "result/height_preview.png" and info["status"] == "done":   # the server's colours, old runs included
        png = maps.height_preview_png(d / "result")
        if png is not None:
            return files.send(request, png, {"Cache-Control": "no-cache"})
    f = (d / path).resolve()
    if not f.is_relative_to(d.resolve()) or not f.is_file() or f.name.endswith(".tmp"):
        raise _err(404, f"no file {path} in run {run_id}")
    headers = {"Cache-Control": "no-cache"} if info["status"] in ("done", "failed") \
        else {"Cache-Control": "no-store"}   # finished: revalidate (304 when unchanged); still running: never keep
    return files.send(request, f, headers)
