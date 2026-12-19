"""Simulator backends: the only place that touches the EDMORE twin or the official grader.

EdmoreBackend    LIVE. Starts the local Python twin, runs the unmodified official grader (mlm3.skills) through
                 bench_runner.py (which only adds acquisition counting), stops the twin. Needs the pinned upstream clones.
ReplayBackend    OFFLINE. Returns genuinely recorded official results keyed by the skill-file hash. Never invents a result.
SyntheticBackend TESTS ONLY. Deterministic fake grader, tagged evidence_kind='synthetic'.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path

from .config import ROOT, check_seeds


class BackendError(RuntimeError):
    """Environment-level failure (counts as SIM_INIT_FAILURE, never as a candidate failure)."""


class NoRecordedResult(BackendError):
    """Replay mode has no recorded simulator result for this exact skill file (never fabricated)."""


class SimulatorBackend(ABC):
    evidence_kind = "live"

    @abstractmethod
    def run(self, folder: Path, tasks: list[str], seeds: list[int], partition: str = "dev") -> dict:
        """Return an official-format result: {score, tasks:{t:{score,success_rate,mean_seconds,runs:[...]}}, acquisitions, wall_s}."""


def folder_hashes(folder: Path) -> dict:
    return {p.name[:-3]: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(folder).glob("*.py"))}


class EdmoreBackend(SimulatorBackend):
    evidence_kind = "live"

    def __init__(self, edmore: str | None = None, mlm3: str | None = None, port: int | None = None, python: str | None = None,
                 profile: str | None = None):
        from .config import PROFILES, active_profile
        self.profile = active_profile(profile)
        up = ROOT / PROFILES[self.profile]["upstream_dir"]
        self.edmore = Path(edmore or os.environ.get("EDMORE") or up / "EDMORE")
        self.mlm3 = Path(mlm3 or os.environ.get("MLM3") or up / "MLM3_Challenges")
        self.port = int(port or os.environ.get("MICRA_PORT") or 7536)
        venv = ROOT / "upstream" / ".venv" / "bin" / "python"
        self.python = python or os.environ.get("FACTORY_SIM_PYTHON") or (str(venv) if venv.exists() else sys.executable)

    def problems(self) -> list[str]:
        p = []
        if not (self.edmore / "vendor" / "talos-twin").is_dir():
            p.append(f"EDMORE twin not found at {self.edmore} (run ./setup.sh or export EDMORE=...)")
        if not (self.mlm3 / "mlm3" / "skills.py").is_file():
            p.append(f"official grader not found at {self.mlm3}/mlm3/skills.py (run ./setup.sh or export MLM3=...)")
        return p

    def _start_twin(self, work: Path):
        link = self.port + 1260
        env = {**os.environ, "PYTHONPATH": str(self.mlm3), "TEM_TWIN_WAVE_CACHE": "1", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        log = work / "server.log"
        lf = log.open("w")
        srv = subprocess.Popen([self.python, "-m", "tem_twin3", "--port", str(self.port), "--link-port", str(link), "--engine", "python",
                                "--no-browser", "--no-workbench"], cwd=self.edmore / "vendor" / "talos-twin", env=env, stdout=lf, stderr=subprocess.STDOUT)
        for _ in range(120):
            if srv.poll() is not None:
                raise BackendError("twin exited early: " + " | ".join(log.read_text().splitlines()[-3:]))
            if "Twin ready at" in log.read_text():
                return srv, env
            time.sleep(1)
        srv.kill()
        raise BackendError("twin did not report ready within 120 s")

    @staticmethod
    def _stop_twin(srv):
        srv.terminate()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()

    def run(self, folder, tasks, seeds, partition="dev"):
        seeds = check_seeds(seeds, partition)
        if partition == "dev" and seeds != list(range(seeds[0], seeds[0] + len(seeds))):
            raise BackendError("the official grader takes --first-seed/--seeds, so seeds must be consecutive")
        if self.problems():
            raise BackendError("; ".join(self.problems()))
        folder = Path(folder)
        work = Path(tempfile.mkdtemp(prefix="factory-sim-"))
        t0 = time.time()
        srv, env = self._start_twin(work)
        try:
            skills = work / "skills"
            skills.mkdir()
            for f in folder.glob("*.py"):
                shutil.copy2(f, skills / f.name)
            cmd = [self.python, str(Path(__file__).with_name("bench_runner.py")), str(skills), "--port", str(self.port),
                   "--seeds", str(len(seeds)), "--first-seed", str(seeds[0]), "--partition", partition, "--tasks", *tasks]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600 + 500 * len(seeds) * len(tasks))
            res = skills / "result.json"
            if not res.exists():
                tail = (work / "server.log").read_text().splitlines()[-2:]
                raise BackendError(f"grader produced no result.json (rc={p.returncode}): {(p.stderr or p.stdout)[-400:]} | twin: {tail}")
            out = json.loads(res.read_text())
            out["wall_s"] = time.time() - t0
            out["skill_hashes"] = folder_hashes(skills)
            out["profile"] = self.profile
            out["upstream_commits"] = _commits(self.mlm3, self.edmore)
            return out
        finally:
            self._stop_twin(srv)
            shutil.rmtree(work, ignore_errors=True)

    def run_script(self, script: Path, args: list[str], timeout: float = 1800) -> str:
        """Start a fresh twin, run a FACTORY-SIDE development script (e.g. compat/c2_walk_calibration.py) with the
        simulator Python, return its stdout. Such scripts may read twin truth; they are never part of a skill."""
        if self.problems():
            raise BackendError("; ".join(self.problems()))
        work = Path(tempfile.mkdtemp(prefix="factory-probe-"))
        srv, env = self._start_twin(work)
        try:
            p = subprocess.run([self.python, str(script), str(self.mlm3), str(self.port), *args], env=env, capture_output=True, text=True, timeout=timeout)
            if p.returncode:
                raise BackendError(f"{script.name} failed (rc={p.returncode}): {p.stderr[-400:]}")
            return p.stdout
        finally:
            self._stop_twin(srv)
            shutil.rmtree(work, ignore_errors=True)


class ReplayBackend(SimulatorBackend):
    """Looks up recorded official results by (task, skill-file sha256). Raises KeyError when nothing was recorded."""
    evidence_kind = "replayed"

    def __init__(self, table: dict):
        self.table = table  # {(task, sha256): result_task_block}

    def run(self, folder, tasks, seeds, partition="dev"):
        hashes, out_tasks = folder_hashes(Path(folder)), {}
        for t in tasks:
            key = (t, hashes.get(t))
            if key not in self.table:
                raise NoRecordedResult(f"no recorded official result for {t} with sha256 {hashes.get(t)}")
            out_tasks[t] = self.table[key]
        return dict(tasks=out_tasks, acquisitions={}, wall_s=None, skill_hashes=hashes)


class SyntheticBackend(SimulatorBackend):
    """TEST DOUBLE. ``behaviour(task, source) -> list[run dict]``; fabricates nothing about real hardware."""
    evidence_kind = "synthetic"

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = 0

    def run(self, folder, tasks, seeds, partition="dev"):
        from .scoring import summarize_runs
        self.calls += 1
        out = {}
        for t in tasks:
            runs = self.behaviour(t, (Path(folder) / f"{t}.py").read_text(), list(seeds))
            s = summarize_runs(runs)
            out[t] = dict(score=s["score"], success_rate=s["success_rate"], mean_seconds=s["mean_seconds"], runs=runs)
        return dict(tasks=out, acquisitions={t: [1] * len(seeds) for t in tasks}, wall_s=0.0, skill_hashes=folder_hashes(Path(folder)))


def _commits(mlm3: Path, edmore: Path) -> dict:
    """HEAD commits of the upstream checkouts actually used (recorded with every live result)."""
    out = {}
    for k, d in (("MLM3_Challenges", mlm3), ("EDMORE", edmore)):
        try:
            out[k] = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or None
        except Exception:
            out[k] = None
    return out


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0
