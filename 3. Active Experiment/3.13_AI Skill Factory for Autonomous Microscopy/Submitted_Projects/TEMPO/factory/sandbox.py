"""Run untrusted kernel source in an isolated child process (see sandbox_worker.py for the layers)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

WORKER = Path(__file__).with_name("sandbox_worker.py")


def check_kernel(task: str, source: str, timeout_s: float = 15.0, cpu_s: int = 8, mem_mb: int = 512, profile: str | None = None) -> dict:
    """Validate + oracle-test ``source`` in a sandboxed child. Always returns a dict; never raises on bad source.

    Keys: ok, stage (validate|oracle|sandbox), code, message, clean, oracle, limits_applied.
    ``profile`` selects the benchmark profile whose development-oracle constants are used (default: FACTORY_PROFILE).
    """
    from .config import oracle_params
    params = oracle_params(profile)
    with tempfile.TemporaryDirectory(prefix="factory-sbx-") as cwd:
        try:
            p = subprocess.run([sys.executable, "-I", str(WORKER)], input=json.dumps(
                dict(task=task, source=source, cpu_s=cpu_s, mem_mb=mem_mb, params=params)), capture_output=True, text=True,
                timeout=timeout_s, env={}, cwd=cwd)
        except subprocess.TimeoutExpired:
            return dict(ok=False, stage="sandbox", code="TIMEOUT", message=f"exceeded {timeout_s}s wall time")
    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
    if not lines:
        tail = (p.stderr.strip().splitlines() or ["no output"])[-1][:300]
        return dict(ok=False, stage="sandbox", code="WORKER_CRASH", message=f"rc={p.returncode}: {tail}")
    out = json.loads(lines[-1])
    out["oracle_profile"] = params
    return out
