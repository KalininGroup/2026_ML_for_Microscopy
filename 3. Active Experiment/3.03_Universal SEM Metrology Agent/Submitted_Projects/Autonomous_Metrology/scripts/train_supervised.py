"""Keep a training run alive unattended. Restarts it from its last checkpoint if it crashes or hangs.

    <microsam python> scripts/train_supervised.py --name soimems-trial --minutes 480 [other train.py options]

Options are passed to microscopy.segment.train unchanged: a restart never lowers any setting. It never gives up, and
code fixes are picked up at the next restart. Writes runs/sam/models/<name>/train.out and supervisor.log, and the file
NEEDS_HELP after 3 failures in a row without a new checkpoint, or DONE at the end.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HANG_S = float(os.environ.get("HANG_S", "1200"))  # no output for this long = stuck (normally a line about every minute)


def main() -> int:
    args = sys.argv[1:]
    out = Path("runs/sam/models") / args[args.index("--name") + 1]
    out.mkdir(parents=True, exist_ok=True)
    done, help_, last, output = out / "DONE", out / "NEEDS_HELP", out / "last.pt", out / "train.out"
    done.unlink(missing_ok=True)
    help_.unlink(missing_ok=True)

    def say(msg):
        with (out / "supervisor.log").open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")

    def saved():
        return last.stat().st_mtime if last.exists() else 0.0

    env = os.environ | {"PYTHONPATH": "src", "PYTORCH_ENABLE_MPS_FALLBACK": "1", "PYTHONUNBUFFERED": "1"}
    fails = 0
    while True:
        before = saved()
        with output.open("a") as f:
            p = subprocess.Popen([sys.executable, "-m", "microscopy.segment.train", *args, "--resume"],
                                 stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            say(f"started, pid {p.pid}")
            t0, why = time.time(), ""
            while p.poll() is None:
                time.sleep(5)
                if time.time() - max(t0, output.stat().st_mtime) > HANG_S:
                    why = " (no output: stuck, killed)"
                    break
            try:
                os.killpg(p.pid, signal.SIGKILL)  # also clears data-loading helpers left behind by a crash
            except (ProcessLookupError, PermissionError):
                pass
            code = p.wait()
        if code == 0 and not why:
            say("finished")
            help_.unlink(missing_ok=True)
            done.touch()
            return 0
        if saved() > before:
            fails = 0
            help_.unlink(missing_ok=True)
        fails += 1
        say(f"stopped with code {code}{why}, failure {fails} since the last checkpoint")
        if fails >= 3:
            help_.write_text(f"{fails} failures in a row, see train.out\n")
        time.sleep(10 if fails < 3 else 120)


if __name__ == "__main__":
    sys.exit(main())
