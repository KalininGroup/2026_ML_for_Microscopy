"""Candidate runner: executes untrusted skill code in a subprocess with a timeout and
returns score per seed, acquisitions, wall time and any traceback/error."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

WORKER = Path(__file__).with_name("worker.py")
REPO = Path(__file__).resolve().parents[3]

# outer timeout = per-episode limit (challenge rules) * seeds + startup margin
PER_EPISODE_S = {"mock": 30, "tem-focus-stig": 120, "corrector-ronch": 300}
MARGIN_S = 60


def _timeout(board: str, n_seeds: int) -> float:
    return PER_EPISODE_S[board] * n_seeds + MARGIN_S


def _kill(proc: subprocess.Popen) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def run_candidate(
    code: str,
    board: str,
    seeds: list[int],
    *,
    timeout_s: float | None = None,
    workdir: Path | None = None,
) -> dict:
    """Score candidate code on one board. Never raises for candidate failures."""
    t0 = time.perf_counter()
    workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="foundry-"))
    workdir.mkdir(parents=True, exist_ok=True)
    stem = f"cand-{uuid.uuid4().hex[:8]}"
    cand_path = workdir / f"{stem}.py"
    out_path = workdir / f"{stem}.json"
    cand_path.write_text(code, encoding="utf-8")
    timeout_s = timeout_s if timeout_s is not None else _timeout(board, len(seeds))

    cmd = [
        sys.executable, str(WORKER), "--candidate", str(cand_path),
        "--board", board, "--seeds", ",".join(str(s) for s in seeds), "--out", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(REPO))
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill(proc)
        stdout, stderr = proc.communicate()

    wall = round(time.perf_counter() - t0, 2)
    result = {
        "status": "error", "scores": {}, "acquisitions": {}, "mean_score": None,
        "mean_acquisitions": None, "wall_s": wall, "error": None, "episodes": [],
        "candidate_path": str(cand_path),
    }
    if timed_out:
        result["error"] = f"timeout after {timeout_s:.0f}s"
        return result
    if not out_path.exists():
        result["error"] = f"worker produced no output (rc={proc.returncode}): {(stderr or stdout)[-500:]}"
        return result

    raw = json.loads(out_path.read_text(encoding="utf-8"))
    if raw.get("error"):
        result["error"] = raw["error"]
        return result
    episodes = raw.get("episodes") or []
    result["episodes"] = episodes
    result["scores"] = {str(e["seed"]): e["score"] for e in episodes}
    result["acquisitions"] = {str(e["seed"]): e["used"] for e in episodes}
    if episodes:
        result["mean_score"] = round(sum(e["score"] for e in episodes) / len(episodes), 2)
        result["mean_acquisitions"] = round(sum(e["used"] for e in episodes) / len(episodes), 2)
    errors = [f"seed {e['seed']}: {e['error']}" for e in episodes if e.get("error")]
    result["status"] = "scored"
    if errors:
        result["error"] = "; ".join(errors)
    return result
