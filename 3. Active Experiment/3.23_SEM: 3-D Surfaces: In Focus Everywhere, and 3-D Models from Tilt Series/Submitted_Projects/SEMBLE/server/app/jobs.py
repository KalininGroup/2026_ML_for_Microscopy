"""Job storage on disk. One folder per job, state in job.json, so every worker process sees the same state and a
restart loses nothing. A job id is a hash of its input, so the same upload from two tabs is one job."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config

PUBLIC_KEYS = ("job_id", "kind", "status", "error", "files", "mock", "detector", "params", "timings")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def job_dir(job_id: str) -> Path:
    return config.JOBS_DIR / job_id


def make_id(*parts: bytes | str) -> str:
    h = hashlib.sha256(config.PIPELINE_VERSION.encode())
    for p in parts:
        h.update(b"\0")
        h.update(p if isinstance(p, bytes) else p.encode())
    return h.hexdigest()[:20]


def read(job_id: str) -> dict | None:
    try:
        with open(job_dir(job_id) / "job.json", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write(job_id: str, state: dict) -> None:
    d = job_dir(job_id)
    tmp = d / f"job.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(state), encoding="utf-8")
    # A concurrent status poll can briefly prevent atomic replacement on Windows.
    for attempt in range(6):
        try:
            os.replace(tmp, d / "job.json")
            break
        except PermissionError:
            if os.name != "nt" or attempt == 5:
                raise
            time.sleep(0.01 * (attempt + 1))


def public(state: dict) -> dict:
    return {k: state[k] for k in PUBLIC_KEYS if k in state}


def create(job_id: str, kind: str, detector: str, params: dict, source: dict) -> tuple[dict, bool]:
    """Create the job folder. Returns (state, created). If the job exists and did not fail, it is reused."""
    d = job_dir(job_id)
    existing = read(job_id)
    if existing and existing["status"] != "failed":
        return existing, False
    d.mkdir(parents=True, exist_ok=True)
    state = {"job_id": job_id, "kind": kind, "status": "queued", "error": None, "files": [], "mock": None,
             "detector": detector, "params": params, "source": source, "created": now_iso(), "timings": {}}
    write(job_id, state)
    return state, True


def cleanup(ttl_hours: float) -> int:
    """Delete job folders not touched for ttl_hours. Returns how many were removed."""
    removed, limit = 0, time.time() - ttl_hours * 3600
    if not config.JOBS_DIR.is_dir():
        return 0
    for d in config.JOBS_DIR.iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < limit and (read(d.name) or {}).get("status") in ("done", "failed"):
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        except OSError:
            pass
    return removed


def summary(state: dict) -> dict:
    """What the job list shows. Older jobs have no task or label in their record, so read them from input.zip."""
    src = state.get("source") or {}
    info = {"task": src.get("task"), "label": src.get("label"), "n_frames": src.get("n_frames")}
    if src.get("type") == "upload" and info["task"] is None:
        try:
            import zipfile
            from . import frameset
            with zipfile.ZipFile(job_dir(state["job_id"]) / "input.zip") as zf:
                meta = frameset.from_zip(zf, state.get("kind"))
            info = {"task": meta.get("task"), "label": meta.get("label"), "n_frames": len(meta.get("frames", []))}
        except (OSError, StopIteration, ValueError, KeyError):
            pass
    if src.get("type") == "example":
        info["label"] = info["label"] or src.get("name")
    return {"job_id": state["job_id"], "kind": state.get("kind"), "status": state.get("status"), "mock": state.get("mock"),
            "created": state.get("created"), "finished": state.get("finished"),
            "source": src.get("type"), "total_s": (state.get("timings") or {}).get("total_s"), **info}


def list_all() -> list[dict]:
    """All jobs on disk, newest first."""
    out = []
    if config.JOBS_DIR.is_dir():
        for d in config.JOBS_DIR.iterdir():
            if d.is_dir():
                s = read(d.name)
                if s:
                    out.append(summary(s))
    out.sort(key=lambda j: j.get("created") or "", reverse=True)
    return out
