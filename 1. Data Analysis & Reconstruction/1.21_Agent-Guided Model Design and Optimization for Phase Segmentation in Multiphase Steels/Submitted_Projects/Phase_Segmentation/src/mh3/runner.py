"""run_experiment(): one try for any track (super plan, section 3.5).

B1 (via scripts/run_experiment.py) and the agents (via the loop) both call this,
so the only difference between tracks is who chose the config.

    from mh3.runner import run_experiment
    result = run_experiment({"loss": "focal+dice"}, track="B1", seed=0, idea="...")
    result.status, result.val["iou_martensite"]

Steps: validate the config, make results/runs/<run_id>/, wait for a free GPU,
train in a subprocess (hard timeout), score the validation predictions, return a
RunResult. Never touches the test split. Never raises on a training failure: a
crash, an out-of-memory or a timeout comes back as status="failed".
"""

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from mh3._deps import error_map, load_pair, load_split, score_set
from mh3.config import FIXED, validate_config

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_SCRIPT = os.path.join(REPO, "scripts", "train.py")


@dataclasses.dataclass
class RunResult:
    run_id: str
    status: str  # "ok" | "failed"
    val: dict | None
    gpu_seconds: float
    wall_seconds: float
    error: str | None
    run_dir: str = ""


def gpu_busy():
    """True if another process is computing on the GPU. False if there is no nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(out.strip())


def wait_for_gpu(poll_s=15, log=print, max_wait_s=None):
    """Wait until no other process uses the GPU, at most max_wait_s (default $MH3_GPU_WAIT_S or 1800).

    A desktop GPU always lists other processes, and a forgotten notebook kernel holds the hub's V100:
    without a limit either one stalls a track silently. After the limit the run starts anyway. 0 = don't wait.
    """
    if max_wait_s is None:
        max_wait_s = float(os.environ.get("MH3_GPU_WAIT_S", 1800))
    waited = 0
    while waited < max_wait_s and gpu_busy():
        if waited == 0:
            log("GPU busy with another job, waiting (D8: one GPU job at a time) ...")
        time.sleep(poll_s)
        waited += poll_s
    if max_wait_s and waited >= max_wait_s:
        log(f"GPU still busy after {waited} s, starting anyway")
    return waited


def _run_id(track, cfg, seed):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    digest = hashlib.sha1(json.dumps([cfg, seed, time.time()], sort_keys=True).encode()).hexdigest()[:6]
    return f"{track}-{stamp}-{digest}"


def _tail(path, n=40):
    try:
        with open(path, errors="replace") as fh:
            return "".join(fh.readlines()[-n:]).strip()
    except OSError:
        return ""


def run_experiment(config, track, seed=0, idea="", sources=(), actor="human", *,
                   split="val", budget_s=None, max_epochs=None, timeout_s=900,
                   data_root=None, split_path=None, results_dir=None,
                   pretrained=True, device=None, wait_gpu=True, workers=None):
    """Train and score one config. See the module docstring.

    The keyword-only arguments after * are for tests and smoke runs; normal tries
    use the defaults (8-minute budget, 15-minute timeout, ImageNet weights).
    Raises ValueError for an invalid config or for split="test".
    """
    if split != "val":
        raise ValueError("run_experiment only scores the validation split; "
                         "the test split is read once, by scripts/final_test.py")
    cfg = validate_config(config)
    t0 = time.perf_counter()

    results_dir = results_dir or os.environ.get("MH3_RESULTS", os.path.join(REPO, "results"))
    data_root = data_root or os.environ.get("MH3_DATA", os.path.join(REPO, "data"))
    split_path = split_path or os.environ.get(
        "MH3_SPLIT", os.path.join(REPO, "data", "splits", "split_v2.json"))

    run_id = _run_id(track, cfg, seed)
    run_dir = os.path.join(results_dir, "runs", run_id)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    job = {
        "run_id": run_id, "track": track, "seed": seed, "actor": actor, "idea": idea,
        "sources": list(sources), "split": "val", "split_path": os.path.abspath(split_path),
        "budget_s": budget_s if budget_s is not None else FIXED["budget_s"],
        "max_epochs": max_epochs, "timeout_s": timeout_s, "pretrained": pretrained,
        "device": device, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if workers is not None:
        job["workers"] = workers
    with open(os.path.join(run_dir, "job.json"), "w") as fh:
        json.dump(job, fh, indent=2)

    def finish(status, val=None, gpu_s=0.0, error=None):
        res = RunResult(run_id, status, val, gpu_s, time.perf_counter() - t0, error, run_dir)
        with open(os.path.join(run_dir, "result.json"), "w") as fh:
            json.dump(dataclasses.asdict(res), fh, indent=2)
        return res

    if wait_gpu:
        wait_for_gpu()

    env = dict(os.environ, MH3_DATA=os.path.abspath(data_root))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.join(REPO, "src"), env.get("PYTHONPATH")]))
    log_path = os.path.join(run_dir, "train.log")
    try:
        with open(log_path, "w") as log:
            proc = subprocess.run(
                [sys.executable, TRAIN_SCRIPT, "--run-dir", run_dir],
                stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO, timeout=timeout_s,
            )
    except subprocess.TimeoutExpired:
        return finish("failed", error=f"timeout after {timeout_s} s\n{_tail(log_path, 10)}")
    except OSError as e:
        return finish("failed", error=f"could not start training: {e}")
    if proc.returncode != 0:
        why = f"training exited with code {proc.returncode}"
        if proc.returncode in (-9, 137):
            why += " (killed by the system, almost always out of memory)"
        return finish("failed", error=f"{why}\n{_tail(log_path)}".strip())

    previous = os.environ.get("MH3_DATA")
    os.environ["MH3_DATA"] = os.path.abspath(data_root)  # load_pair reads the data root from here
    try:
        with open(os.path.join(run_dir, "train_meta.json")) as fh:
            meta = json.load(fh)
        ids = load_split(split_path)["val"]
        preds, gts, images = {}, {}, {}
        for sid in ids:
            images[sid], gts[sid] = load_pair(sid)
            preds[sid] = np.array(Image.open(os.path.join(run_dir, "pred_val", f"{sid}.png")))
        val = score_set(preds, gts)
        with open(os.path.join(run_dir, "scores_val.json"), "w") as fh:
            json.dump(val, fh, indent=2)
        maps = os.path.join(run_dir, "error_maps_val")
        os.makedirs(maps, exist_ok=True)
        for sid in ids:
            Image.fromarray(error_map(images[sid], preds[sid], gts[sid])).save(
                os.path.join(maps, f"{sid}.png"))
    except Exception as e:  # scoring problems are failures of this try, not crashes of the caller
        return finish("failed", error=f"scoring failed: {type(e).__name__}: {e}")
    finally:
        if previous is None:
            os.environ.pop("MH3_DATA", None)
        else:
            os.environ["MH3_DATA"] = previous
    return finish("ok", val=val, gpu_s=float(meta.get("gpu_seconds", 0.0)))
