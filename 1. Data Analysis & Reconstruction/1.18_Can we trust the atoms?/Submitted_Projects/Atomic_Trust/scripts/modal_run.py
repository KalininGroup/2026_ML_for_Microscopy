"""Run the whole pipeline on Modal (GPU + many CPU cores) and bring the results back.

    modal run scripts/modal_run.py::main --smoke           # ~15 min plumbing check: 3 scenes per subsplit
    modal run --detach scripts/modal_run.py::main          # full run; keeps going if this terminal closes
    modal run scripts/modal_run.py::download           # fetch results/ from the volume (any time)
    modal run scripts/modal_run.py::status             # last lines of the remote log
    modal run scripts/modal_run.py::check_repro            # rerun the smoke test from scratch, compare every file
    modal run scripts/modal_run.py::environment        # exact package versions of the run image

The code is the GitHub commit of `main` at launch time (pinned by its SHA, recorded in results/modal_run.json).
Data, cache and results live on the Modal Volume "trust118v2", so a stopped or failed run resumes where it
stopped: rerun the same command. BM3D and the other CPU enhancers use one worker per reserved core; set
--workers equal to CPU (never os.cpu_count(), which reports the whole host).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

REPO = "https://github.com/SAAR-Lab/mic-can-we-trust-atoms"
CPU = 32
GPU = "L4"
MEMORY_MB = 65536
TIMEOUT_S = 6 * 3600
VOL = "/vol"

app = modal.App("trust118-run")
# Volume v2: no limit on the number of files (v1 stops at 500 000; the cache holds one file per
# image, enhancer and detector, about 600 000 files for a full run).
volume = modal.Volume.from_name("trust118v2", create_if_missing=True, version=2)


def _sha(ref: str = "main") -> str:
    out = subprocess.run(["git", "ls-remote", REPO, ref], capture_output=True, text=True, check=True).stdout
    return out.split()[0]


SHA = _sha() if modal.is_local() else "remote"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch>=2.0", "numpy>=1.24", "scipy>=1.10", "pandas>=2.0,<3", "matplotlib>=3.7",
                 "scikit-learn>=1.3", "scikit-image>=0.21", "bm3d>=4.0", "h5py>=3.8,<4")
    .run_commands(f"git clone {REPO} /root/repo && cd /root/repo && git checkout {SHA}",
                  "pip install -e '/root/repo/starter[synthetic,wei]' -e /root/repo")
    .env({"TRUST118_WORK": "/root/repo", "TRUST118_DATA": f"{VOL}/data", "TRUST118_CACHE": f"{VOL}/cache118",
          "TRUST118_OUT": f"{VOL}/results", "PYTHONUNBUFFERED": "1"})
)


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MB, timeout=TIMEOUT_S, volumes={VOL: volume})
def run(smoke: bool = False, stage: str = "all", workers: int = CPU) -> dict:
    import torch

    out = Path(VOL) / "results"
    out.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "-C", "/root/repo", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(sha=sha, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, cpu=CPU,
                workers=workers, smoke=smoke, stage=stage, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(json.dumps(meta), flush=True)

    stop = threading.Event()

    def committer():  # persist progress so that a crash or timeout resumes instead of recomputing BM3D
        while not stop.wait(600):
            try:
                volume.commit()
            except Exception as e:  # noqa: BLE001
                print(f"[modal] volume commit failed: {e!r}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    args = [sys.executable, "-u", "-m", "trust118.run_all", "--stage", stage, "--workers", str(workers)]
    if smoke:
        args += ["--max-scenes", "3", "--net-steps", "200"]
    t0 = time.time()
    with open(out / ("modal_run_smoke.log" if smoke else "modal_run.log"), "a") as logf:
        proc = subprocess.Popen(args, cwd="/root/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
            logf.write(line)
            logf.flush()
        code = proc.wait()
    stop.set()
    meta.update(exit_code=code, hours=round((time.time() - t0) / 3600, 2),
                finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    target = out / ("smoke-3" if smoke else ".")
    target.mkdir(parents=True, exist_ok=True)
    (target / "modal_run.json").write_text(json.dumps(meta, indent=1))
    volume.commit()
    print(json.dumps(meta), flush=True)
    return meta


def _download(prefix: str, dest: Path, skip=("predictions/",), vol=None) -> int:
    """Copy every file under prefix to dest; a full-run download leaves smoke-run folders out."""
    n = 0
    vol = vol or volume
    for e in vol.listdir(prefix, recursive=True):
        rel = Path(e.path).relative_to(prefix)
        if (e.type != modal.volume.FileEntryType.FILE or any(s in e.path for s in skip)
                or ("smoke" not in prefix and rel.parts[0].startswith("smoke-"))):
            continue
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            for chunk in vol.read_file(e.path):
                f.write(chunk)
        n += 1
    return n


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MB, timeout=TIMEOUT_S, volumes={VOL: volume})
def repro(workers: int = CPU) -> dict:
    """Recompute the 3-scene smoke run in fresh cache/results folders on a new container."""
    import os
    import shutil

    fresh = Path(VOL) / "repro"
    shutil.rmtree(fresh, ignore_errors=True)
    env = dict(os.environ, TRUST118_CACHE=str(fresh / "cache118"), TRUST118_OUT=str(fresh / "results"))
    code = subprocess.run([sys.executable, "-u", "-m", "trust118.run_all", "--stage", "all", "--workers",
                           str(workers), "--max-scenes", "3", "--net-steps", "200"], cwd="/root/repo", env=env).returncode
    sha = subprocess.run(["git", "-C", "/root/repo", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    volume.commit()
    return dict(exit_code=code, sha=sha, gpu=torch_gpu())


def torch_gpu():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


@app.function(image=image)
def freeze_env() -> str:
    import platform
    pkgs = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    return f"# python {platform.python_version()} | {platform.platform()}\n" + pkgs


@app.local_entrypoint()
def environment(dest: str = ""):
    text = freeze_env.remote()
    p = Path(dest) if dest else Path(__file__).resolve().parents[1] / "results" / "environment.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    print(f"{len(text.splitlines())} lines -> {p}")


@app.local_entrypoint()
def main(smoke: bool = False, stage: str = "all", workers: int = CPU):
    print(f"code: {REPO} @ {SHA[:7]} | {GPU} + {CPU} cores, {MEMORY_MB // 1024} GiB, timeout {TIMEOUT_S // 3600} h")
    meta = run.remote(smoke=smoke, stage=stage, workers=workers)
    print("finished:", meta)
    download(smoke=smoke)


@app.local_entrypoint()
def download(smoke: bool = False, dest: str = ""):
    """Copy the volume's results to results/ (git-ignored); the deliverable builder reads them from there."""
    root = Path(__file__).resolve().parents[1]
    prefix = "results/smoke-3" if smoke else "results"
    target = Path(dest) if dest else root / ("results/smoke-3" if smoke else "results")
    n = _download(prefix, target)
    print(f"{n} files -> {target} (official prediction CSVs left on the volume: "
          f"modal volume get trust118v2 {prefix}/ladder/predictions)")
    errs = target / "errors.json"
    if errs.exists():
        print("steps that failed and were recorded:", [e["step"] for e in json.loads(errs.read_text())])


@app.local_entrypoint()
def check_repro(rerun: bool = True):
    """Rerun the smoke test from scratch on a new container (run B) and compare it with the first one (run A)."""
    root = Path(__file__).resolve().parents[1]
    if rerun:
        print(repro.remote())
    base = root / "results" / "reproducibility"
    for name, prefix in (("run_a", "results/smoke-3"), ("run_b", "repro/results/smoke-3")):
        print(name, _download(prefix, base / name, skip=()), "files")
    subprocess.run([sys.executable, str(root / "scripts" / "compare_runs.py"), str(base / "run_a"), str(base / "run_b"),
                    "--out", str(base / "REPRODUCIBILITY_smoke3.md"),
                    "--title", "Reproducibility check: the 3-scene run, twice from scratch"], check=True)


@app.local_entrypoint()
def status(lines: int = 40, smoke: bool = False):
    name = "results/modal_run_smoke.log" if smoke else "results/modal_run.log"
    try:
        data = b"".join(volume.read_file(name)).decode(errors="replace")
    except Exception as e:  # noqa: BLE001
        print(f"no log yet ({e!r})")
        return
    print("\n".join(data.splitlines()[-lines:]))
