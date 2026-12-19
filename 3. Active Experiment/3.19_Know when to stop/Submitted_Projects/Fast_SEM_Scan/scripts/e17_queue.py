"""E17: train the 9 outer models one at a time, with the waits and stops of scripts/e16_queue.py (imported).

    .venv/Scripts/python.exe -I -u scripts/e17_queue.py
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e16_queue as q  # noqa: E402

q.OUT_ROOT = ROOT / "runs_e17"
q.ERRORS = ROOT / "logs" / "e17_queue_errors.log"
q.DEADLINE = dt.datetime(2026, 12, 16, 18, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5)))
q.say = lambda msg: print(f"[e17-queue {q.now().isoformat(timespec='seconds')}] {msg.replace('E16', 'E17')}", flush=True)


def run_one(fold: str, seed: int) -> int:
    cmd = [sys.executable, "-I", "-u", str(ROOT / "scripts" / "e17_train.py"), "--fold", fold, "--seed", str(seed)]
    q.say("run: " + " ".join(cmd[1:]))
    p = subprocess.Popen(cmd, cwd=ROOT)
    while p.poll() is None:
        time.sleep(30)
        if q.q15.disk_free_gb() < q.MIN_DISK_GB:
            p.kill()
            p.wait()
            q.say(f"STOP: disk short; killed {fold} seed {seed}")
            return -999
    return p.returncode


q.run_one = run_one

if __name__ == "__main__":
    sys.exit(q.main())
