"""Run solvers on episodes and write one run record per episode (docs/decisions/0003, sections 3 and 4).

    python -m bench.run --solver s2_stack_baseline --tasks S2-a --seeds smoke
    python -m bench.run --solver s3_topview_baseline --tasks S3-d --seeds smoke --params '{"n_frames": 7}'

Tasks: a comma list (S2-a,S2-b) or a family (S2 = S2-a ... S2-d). Seeds: a named set (SEED_SETS: smoke, dev,
val-fast, val, test) or a comma list. Seeds 900 to 999 are reserved and need --allow-reserved (docs/decisions/0005).
Backend: harness only in v0.

Run records go to ``runs/<task>/<solver>/<UTC time>_seed<seed>/`` (or $BENCH_RUNS_DIR). The run id is
``<UTC time>_<task>_<solver>_seed<seed>``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import backends, registry
from .env import REPO_ROOT, mlm3, task_spec

# Seed split of the practice seeds (docs/decisions/0005). Seeds of one number share the specimen and the hidden
# instrument errors across the tasks of a specimen (S2-a/S2-b, S2-c/S2-d), so the split is by seed, never by episode.
SPLITS = {"train": range(0, 800), "val": range(800, 850), "test": range(850, 900), "reserved": range(900, 1000)}
SEED_SETS = {"smoke": [3], "dev": list(range(5)),
             "val-fast": list(range(800, 810)),         # the standard evaluation (python -m bench.eval)
             "val": list(SPLITS["val"]), "test": list(SPLITS["test"]),
             "holdout": list(range(500, 510))}          # old set, now inside train: kept so old commands still run
ALL_TASKS = {"S2": ["S2-a", "S2-b", "S2-c", "S2-d"], "S3": ["S3-a", "S3-b", "S3-c", "S3-d"]}
PRACTICE_SEED_LIMIT = 1000           # mlm3: truth is available for seeds below this


def split_of(seed: int) -> str | None:
    """train, val, test or reserved for a practice seed, None for any other number."""
    return next((name for name, r in SPLITS.items() if int(seed) in r), None)


STATUSES = ("queued", "running", "done", "failed", "cancelled")


def runs_dir() -> Path:
    return Path(os.environ.get("BENCH_RUNS_DIR", REPO_ROOT / "runs"))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_tasks(text: str) -> list:
    out = []
    for t in [x.strip() for x in text.split(",") if x.strip()]:
        out += ALL_TASKS.get(t, [t])
    for t in out:
        task_spec(t)
    return out


def parse_seeds(text: str) -> list:
    if text in SEED_SETS:
        return list(SEED_SETS[text])
    return [int(x) for x in text.split(",") if x.strip()]


# ------------------------------------------------------------------------------------------- run ids and folders
def run_id_parts(run_id: str):
    """(stamp, task, solver, seed) from a run id, or None if it is not one."""
    try:
        stamp, task, rest = run_id.split("_", 2)
        solver, seed = rest.rsplit("_seed", 1)
        seed = int(seed)
    except ValueError:
        return None
    if not (stamp.replace("-", "").isalnum() and registry.NAME_RE.match(solver) and task[:2] in ("S2", "S3")
            and task.replace("-", "").isalnum()):
        return None
    return stamp, task, solver, seed


def run_dir_of(run_id: str, root: Path | None = None) -> Path | None:
    parts = run_id_parts(run_id)
    if parts is None:
        return None
    stamp, task, solver, seed = parts
    return (root or runs_dir()) / task / solver / ("%s_seed%d" % (stamp, seed))


def read_run(run_dir: Path) -> dict | None:
    try:
        return json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_run(run_dir: Path, info: dict) -> None:
    run_dir = Path(run_dir)
    tmp = run_dir / ("run.json.%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    os.replace(tmp, run_dir / "run.json")       # atomic: a reader never sees half a file


def git_commit() -> str | None:
    """Short commit of the repo (+ "-dirty"), or $BENCH_GIT_COMMIT for a copy without .git (the remote machines)."""
    if os.environ.get("BENCH_GIT_COMMIT"):
        return os.environ["BENCH_GIT_COMMIT"]
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                             timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (sha + ("-dirty" if dirty else "")) or None
    except (OSError, subprocess.SubprocessError):
        return None


def prepare_run(solver: str, task: str, seed: int, params: dict | None = None, backend: str = "harness",
                root: Path | None = None, allow_reserved: bool = False) -> Path:
    """Check the request and create the run folder with run.json (status queued). Returns the folder."""
    if backend not in backends.BACKENDS:
        raise ValueError("backend must be one of: %s" % ", ".join(backends.BACKENDS))
    task_spec(task)
    if not 0 <= int(seed) < PRACTICE_SEED_LIMIT:
        raise ValueError("seed %s is not a practice seed: use 0 to %d (scoring needs the truth of the task)"
                         % (seed, PRACTICE_SEED_LIMIT - 1))
    if split_of(seed) == "reserved" and not allow_reserved:
        raise ValueError("seed %s is reserved (900 to 999, docs/decisions/0005): pass allow_reserved to use it" % seed)
    S = registry.load(solver)
    if not registry.supports(S, task):
        raise ValueError("solver %s does not do task %s (it does %s)" % (solver, task, ", ".join(S.tasks)))
    merged = registry.merge_params(S, params)
    root = Path(root or runs_dir())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for k in range(100):
        st = stamp if k == 0 else "%s-%d" % (stamp, k)
        d = root / task / solver / ("%s_seed%d" % (st, int(seed)))
        try:
            d.mkdir(parents=True)
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("could not make a run folder")
    info = {"run_id": "%s_%s_%s_seed%d" % (st, task, solver, int(seed)), "solver": solver, "task": task,
            "seed": int(seed), "split": split_of(seed), "params": merged, "backend": backend, "git_commit": git_commit(),
            "status": "queued", "error": None, "created": now_iso(), "started": None, "finished": None,
            "instrument_time_s": None, "wall_time_s": None, "n_frames": 0, "score": None,
            "cost": {"tokens_in": 0, "tokens_out": 0, "usd": 0.0}, "files": []}
    write_run(d, info)
    return d


# ------------------------------------------------------------------------------------------- outputs
def _colormap(x, lo, hi, cmap="viridis"):
    """RGB uint8 image of x scaled to [lo, hi]; NaN is black."""
    import matplotlib
    t = np.clip((np.asarray(x, float) - lo) / max(hi - lo, 1e-12), 0, 1)
    rgb = (matplotlib.colormaps[cmap](t)[..., :3] * 255).astype(np.uint8)
    rgb[~np.isfinite(x)] = 0
    return rgb


def _save_s2_result(run_dir: Path, sub: dict) -> dict:
    """Save image, maps and the height preview. Returns the colour range of the preview (for the viewer legend)."""
    from PIL import Image
    out = run_dir / "result"
    out.mkdir(exist_ok=True)
    Image.fromarray(np.asarray(sub["image"], np.uint8)).save(out / "image.png", compress_level=1)
    h = np.asarray(sub["height_um"], np.float32)
    np.save(out / "height_um.npy", h)
    np.save(out / "focus_wd_mm.npy", np.asarray(sub["focus_wd_mm"], np.float32))
    lo, hi = np.nanpercentile(h, [1, 99]) if np.isfinite(h).any() else (0.0, 1.0)
    Image.fromarray(_colormap(h, lo, hi)).save(out / "height_preview.png", compress_level=1)
    return {"height_um": [round(float(lo), 4), round(float(hi), 4)]}


def _save_s2_diagnostics(run_dir: Path, twin, height_um) -> dict:
    """Height error map against the truth of the last frame (practice seeds only). Returns summary numbers."""
    from PIL import Image
    from mlm3.sem.api import last_truth
    L = last_truth(twin, ("wd_true_m",))
    h_true = -np.asarray(L["wd_true_m"], float) * 1e6
    err = np.asarray(height_um, float) - h_true
    err -= np.nanmean(err)                      # an overall offset is not scored
    lim = float(np.nanpercentile(np.abs(err), 99)) or 1.0
    d = run_dir / "diagnostics"
    d.mkdir(exist_ok=True)
    Image.fromarray(_colormap(err, -lim, lim, "RdBu_r")).save(d / "height_error.png", compress_level=1)
    return {"height_error_p99_um": round(lim, 4), "height_error_rms_um": round(float(np.sqrt(np.nanmean(err ** 2))), 4)}


def _check_s2(sub: dict, spec: dict, rec) -> None:
    """The last grabbed frame must be the task field (score_s2 reads its truth), and the arrays its shape."""
    from mlm3.sem import SEMCAL
    for k in ("image", "focus_wd_mm", "height_um"):
        if k not in sub:
            raise ValueError("S2 submission has no %s" % k)
    w, h = SEMCAL["store_resolutions"][spec["store"]]
    if rec.last_frame_shape is None:
        raise ValueError("no frame was grabbed")
    if rec.last_frame_shape != (h, w):
        raise ValueError("last grabbed frame is %s, the task field is %s: grab the task field last"
                         % (rec.last_frame_shape, (h, w)))
    mag = (rec.last_frame_state or {}).get("mag")
    if mag is None or abs(mag - spec["mag"]) > 1e-3 * spec["mag"]:
        raise ValueError("last grabbed frame at magnification %s, the task needs %s" % (mag, spec["mag"]))
    for k in ("image", "focus_wd_mm", "height_um"):
        if np.shape(sub[k]) != (h, w):
            raise ValueError("%s has shape %s, the task field is %s" % (k, np.shape(sub[k]), (h, w)))


def list_files(run_dir: Path) -> list:
    run_dir = Path(run_dir)
    return sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*")
                  if p.is_file() and not p.name.endswith(".tmp"))


# ------------------------------------------------------------------------------------------- one episode
def open_session(task, seed, backend="harness", port=None):
    """The session of an episode, on exactly the backend asked for (bench/backends.py). Tests replace this."""
    return backends.open_session(task, seed, backend, port)


def request_cancel(run_dir) -> bool:
    """Ask a queued or running run to stop. It stops at its next instrument call. False if it already ended."""
    run_dir = Path(run_dir)
    info = read_run(run_dir)
    if info is None or info.get("status") not in ("queued", "running"):
        return False
    (run_dir / "cancel").write_text(now_iso(), encoding="utf-8")
    return True


def _final_aperture_um(twin) -> float | None:
    try:
        return float(twin.Get("AP_APERTURESIZE", 0)[1]) * 1e6
    except Exception:                           # noqa: BLE001 - not every test double answers this
        return None


TIME_SCALE_S = {"S1": 60.0, "S2": 600.0, "S3": 1800.0}      # mlm3.sem.score: score x 1 / (1 + t / scale)


def _clock_at_submit(score: dict, t_submit: float, task: str) -> dict:
    """Score at the time the solution returned, as the organisers' evaluate.py does (it stops the clock there).
    An mlm3 without Session.stop_clock reads the clock later, after the bench has saved the result; undo that."""
    t = float(score.get("time_s", t_submit))
    if t <= t_submit + 1e-6:
        return score
    scale = TIME_SCALE_S[task[:2]]
    out = dict(score, time_s=t_submit)
    out["score"] = float(score["score"]) * (1 + t / scale) / (1 + t_submit / scale)
    return out


def execute_run(run_dir) -> dict:
    """Play the episode of a prepared run folder, score it and finish run.json. Never raises for a solver error:
    the run ends as failed with the error in run.json and the traceback in error.txt."""
    from .episode import MIN_S2_APERTURE_UM, Episode, RunCancelled
    run_dir = Path(run_dir)
    info = read_run(run_dir)
    if info is None:
        raise FileNotFoundError("no run.json in %s" % run_dir)
    info.update(status="running", started=now_iso(), error=None)
    write_run(run_dir, info)
    t0 = time.time()
    ep, s, workdir = None, None, tempfile.mkdtemp(prefix="bench-")
    try:
        mlm3()
        from mlm3.sem.score import score_s2, score_s3
        task, seed = info["task"], int(info["seed"])
        spec = task_spec(task)
        solver = registry.load(info["solver"])
        if (run_dir / "cancel").exists():
            raise RunCancelled("cancelled before it started")
        port = (info.get("microscope") or {}).get("port")       # the twin this acquisition was given
        s = open_session(task, seed, info["backend"], port) if port else open_session(task, seed, info["backend"])
        ep = Episode(s, run_dir, workdir, spec)
        try:
            from mlm3.sem import CAL
            ep.apertures_um = list(CAL["apertures_um"])
        except Exception:                       # noqa: BLE001
            pass
        ep.recorder.write_progress(step="acquiring")
        if task.startswith("S2") and ep.apertures_um:
            ap0 = _final_aperture_um(s.twin)
            if ap0 is not None and ap0 < MIN_S2_APERTURE_UM - 1e-6:    # left there by an earlier user of the twin
                s.twin.Set("DP_APERTURE", ep.apertures_um.index(MIN_S2_APERTURE_UM))
                ep.log("aperture_reset", was_um=ap0, now_um=MIN_S2_APERTURE_UM)
        ep.log("start", solver=info["solver"], params=info["params"], task=task, seed=seed)
        with ep.guarded():
            sub = solver.solve(ep, dict(info["params"]))
        info["solve_wall_s"] = round(time.time() - t0, 3)
        t_submit = float(s.clock_s)             # the organisers' evaluation stops the clock when the solution returns
        if hasattr(s, "stop_clock"):
            s.stop_clock()
        ep.log("submitted", instrument_time_s=t_submit)
        ep.recorder.check_cancel()              # cancelled during the last call: nothing goes on to the analysis
        ep.recorder.write_progress(step="scoring")
        if task.startswith("S2"):
            ap = _final_aperture_um(s.twin)
            info["final_aperture_um"] = None if ap is None else round(ap, 2)
            if ap is not None and ap < MIN_S2_APERTURE_UM - 1e-6:
                raise ValueError("the run ended with a %.0f um aperture. S2 needs 20 um or larger, a smaller one "
                                 "scores 0" % ap)
        if not isinstance(sub, dict):
            raise ValueError("solve() must return a dict, got %s" % type(sub).__name__)
        if task.startswith("S2"):
            _check_s2(sub, spec, ep.recorder)
            info["color_ranges"] = _save_s2_result(run_dir, sub)
            score = score_s2(s, np.asarray(sub["height_um"]), np.asarray(sub["focus_wd_mm"]))
            if seed < PRACTICE_SEED_LIMIT:
                info["diagnostics"] = _save_s2_diagnostics(run_dir, s.twin, sub["height_um"])
        else:
            path = Path(str(sub.get("model_path", "")))
            if not path.is_file():
                raise ValueError("S3 submission: model_path %s is not a file" % path)
            (run_dir / "result").mkdir(exist_ok=True)
            model = run_dir / "result" / ("model" + path.suffix.lower())
            shutil.copyfile(path, model)
            score = score_s3(s, str(model))
        score = _clock_at_submit(score, t_submit, task)
        info["score"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in score.items()}
        info["instrument_time_s"] = round(float(score.get("time_s", s.clock_s)), 4)
        info["status"] = "done"
    except RunCancelled as e:
        info["status"] = "cancelled"
        info["error"] = "Cancelled: %s. The frames taken so far are kept, no result was made." % e
    except Exception as e:                      # the run fails, the bench goes on
        info["status"] = "failed"
        info["error"] = "%s: %s" % (type(e).__name__, e)
        if isinstance(e, (ConnectionError, TimeoutError, OSError)) and info.get("backend") == backends.EDMORE:
            n = len(ep.recorder.frames) if ep is not None else 0
            info["error"] = ("The microscope stopped answering after %d frame(s): %s. The acquisition is incomplete, "
                             "so nothing was reconstructed. Check the twin and start again." % (n, e))
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        if ep is not None:
            rec = ep.recorder
            t_inst = float(s.clock_s) if s is not None else 0.0
            if info.get("instrument_time_s") is None:
                info["instrument_time_s"] = round(t_inst, 4)
            (run_dir / "meta.json").write_text(json.dumps(rec.meta(info["task"], info["seed"], t_inst), indent=2))
            info["n_frames"] = len(rec.frames)
            ep.log("end", status=info["status"])
            ep.close()
        shutil.rmtree(workdir, ignore_errors=True)
        info["wall_time_s"] = round(time.time() - t0, 3)
        info["finished"] = now_iso()
        info["files"] = list_files(run_dir)
        write_run(run_dir, info)
    return info


def run_one(solver, task, seed, params=None, backend="harness", root=None) -> dict:
    return execute_run(prepare_run(solver, task, seed, params, backend, root))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.run", description=__doc__.split("\n")[0])
    ap.add_argument("--solver", required=True, help="folder name under solvers/")
    ap.add_argument("--tasks", required=True, help="S2-a,S2-b or S2 or S3")
    ap.add_argument("--seeds", default="smoke", help="%s or a comma list" % ", ".join(SEED_SETS))
    ap.add_argument("--params", default="{}", help="JSON object of solver parameters")
    ap.add_argument("--backend", default="harness", choices=list(backends.BACKENDS))
    ap.add_argument("--runs-dir", default=None, help="default: runs/ in the repo or $BENCH_RUNS_DIR")
    ap.add_argument("--allow-reserved", action="store_true", help="allow the reserved seeds 900 to 999")
    a = ap.parse_args(argv)
    params = json.loads(a.params)
    if not isinstance(params, dict):
        ap.error("--params must be a JSON object")
    failed = 0
    for task in parse_tasks(a.tasks):
        for seed in parse_seeds(a.seeds):
            d = prepare_run(a.solver, task, seed, params, a.backend, a.runs_dir and Path(a.runs_dir),
                            a.allow_reserved)
            print("run %s -> %s" % (read_run(d)["run_id"], d), flush=True)
            info = execute_run(d)
            sc = info.get("score") or {}
            print("  %s: score %s, instrument time %s s, wall %s s, %d frames%s"
                  % (info["status"], sc.get("score"), info["instrument_time_s"], info["wall_time_s"],
                     info["n_frames"], ("\n  error: " + info["error"]) if info["error"] else ""), flush=True)
            if sc:
                print("  " + json.dumps(sc), flush=True)
            failed += info["status"] != "done"
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
