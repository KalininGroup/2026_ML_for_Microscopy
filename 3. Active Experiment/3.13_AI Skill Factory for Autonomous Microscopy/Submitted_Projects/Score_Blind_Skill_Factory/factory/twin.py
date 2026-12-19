"""Start one twin, and always stop it when done.

    from factory.twin import twin
    with twin(slot=1) as port: ...            # fast Python engine; each slot has its own ports, so they run in parallel
    with twin(headless=True) as port: ...     # the method in the kit README (for the final check)
"""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from factory.paths import KIT, PORTS, TWIN_DIR


def ports(slot=0, headless=False):
    if headless:
        return PORTS["headless"]
    return tuple(p + 10 * slot for p in PORTS["fast"])


def _die_with_parent():
    """Linux: make sure the twin does not outlive its parent (the python that started it), even if the parent dies."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG
    except Exception:
        pass


def _stop(p):
    """Stop the twin with all its children. Windows: taskkill /T; Linux / mac: the whole process group."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)            # start_new_session=True, so pgid == pid
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=5)
            os.killpg(p.pid, signal.SIGKILL)  # even if the main process ended first, stop any grandchildren
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass


def _open(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


@contextmanager
def twin(slot=0, headless=False, wait_s=180):
    port, link, bench = ports(slot, headless)
    if _open(port):
        raise RuntimeError(f"port {port} is in use: use another slot, or wait for the previous twin to finish")
    engine = ["--headless"] if headless else ["--engine", "python", "--no-browser"]
    cmd = [sys.executable, "-m", "tem_twin3", *engine, "--host", "127.0.0.1", "--web-host", "127.0.0.1",
           "--port", str(port), "--link-port", str(link), "--workbench-port", str(bench)]
    log = Path(tempfile.gettempdir()) / f"twin_{port}.log"
    posix = {} if os.name == "nt" else {"start_new_session": True, "preexec_fn": _die_with_parent}
    started = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=TWIN_DIR, stdout=fh, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **posix)
        try:
            t0 = time.time()
            while not _open(port):
                if p.poll() is not None or time.time() - t0 > wait_s:
                    raise RuntimeError(f"the twin did not start; log: {log}")
                time.sleep(0.5)
            # Even with the port open, the headless page may not be connected yet: wait for "Twin ready" in the log
            while "Twin ready" not in log.read_text(encoding="utf-8", errors="replace"):
                if p.poll() is not None or time.time() - t0 > wait_s:
                    raise RuntimeError(f"the twin did not become ready; log: {log}")
                time.sleep(0.5)
            time.sleep(1)
            yield port
        finally:
            _stop(p)
            p.wait()
            _note_twin_time(slot, time.time() - started)


def _note_twin_time(slot, seconds):
    """If the factory (07) set FACTORY_TWIN_LOG, append one line with the time this twin was used.
    This is how 07 counts the twin time the LLM spends on experiments."""
    path = os.environ.get("FACTORY_TWIN_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"slot": slot, "seconds": round(seconds, 1)}) + "\n")


def bench():
    """Load the grading module mlm3.skills (provides connect, prepare, check, metrics)."""
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    from mlm3 import skills
    return skills
