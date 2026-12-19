"""The microscope behind a run: one adapter, two backends with the same SmartSEM calls.

  edmore    option A: the GeminiSEM twin of EDMORE, a separate process reached over its SmartSEM API
            (SEM_HOST and SEM_PORTS, a comma list such as "8400,8500"; default 127.0.0.1:8400, twin 2 of the team
            server, kept for the web app). One twin is one microscope: one acquisition at a time on each, so the
            number of ports is the number of acquisitions that can run side by side.
  harness   option B: the challenge harness (mlm3.sem.GeminiSEM), inside the worker process.

Nothing here falls back from one to the other: a run on the twin that cannot reach the twin fails and says so.
"""
from __future__ import annotations

import os
import socket

from .env import mlm3

EDMORE, HARNESS = "edmore", "harness"
BACKENDS = (EDMORE, HARNESS)
LABELS = {EDMORE: "GeminiSEM twin (EDMORE, SmartSEM API)", HARNESS: "Challenge harness (in-process)"}


class SemOffline(ConnectionError):
    """The microscope does not answer. The message is for the user."""


def ports() -> list:
    """The twins the app may use, in order of preference. SEM_PORTS (comma list), else SEM_PORT, else 8400."""
    text = os.environ.get("SEM_PORTS") or os.environ.get("SEM_PORT") or "8400"
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if part.isdigit() and int(part) not in out:
            out.append(int(part))
    return out or [8400]


def address(port: int | None = None) -> tuple:
    return os.environ.get("SEM_HOST", "127.0.0.1"), int(port or ports()[0])


def default() -> str:
    b = os.environ.get("SEM_BACKEND", EDMORE)
    return b if b in BACKENDS else EDMORE


def status(backend: str | None = None, timeout: float = 20.0, port: int | None = None) -> dict:
    """Is the microscope there? Never raises: {"backend", "label", "ok", "error", ...}. On the twin this opens a
    connection and asks for the instrument state (no instrument time, nothing moves). The first answer after a twin
    starts took 14 s on the team server (it compiles its column model), hence the long timeout."""
    backend = backend or default()
    out = {"backend": backend, "label": LABELS.get(backend, backend), "ok": False, "error": None}
    if backend == HARNESS:
        try:
            mlm3()
            out["ok"] = True
        except Exception as e:                                  # noqa: BLE001 - the reason goes to the user
            out["error"] = "The challenge library could not be loaded: %s" % e
        return out
    if backend != EDMORE:
        out["error"] = "unknown backend: %s" % backend
        return out
    host, port = address(port)
    out.update(host=host, port=port)
    try:
        mlm3()
        from mlm3 import edmore
        edmore.setup()
        from sem_twin.client import EmApiCtrl
    except Exception as e:                                      # noqa: BLE001
        out["error"] = "The twin's client library (EDMORE) could not be loaded: %s" % e
        return out
    api = EmApiCtrl(host=host, port=port, timeout=timeout)
    try:
        api.InitialiseRemoting()
        st = api.TwinStatus()
        st = st if isinstance(st, dict) else {}
        out["ok"] = True
        out["state"] = {k: st[k] for k in ("name", "runup", "vacuum", "kv", "mag", "wd_mm", "aperture_um", "stub", "seed")
                        if isinstance(st.get(k), (int, float, str, bool))}
    except socket.timeout:
        out["error"] = ("The GeminiSEM twin at %s:%d accepted the connection but did not answer within %.0f s. "
                        "It may be busy rendering a frame for someone else." % (host, port, timeout))
    except (ConnectionError, OSError) as e:
        out["error"] = "The GeminiSEM twin is not reachable at %s:%d (%s)." % (host, port, e)
    except Exception as e:                                      # noqa: BLE001
        out["error"] = "The GeminiSEM twin at %s:%d answered with an error: %s" % (host, port, e)
    finally:
        api.close()
    return out


def samples() -> list:
    """The stubs on the twin's holder (a fixed table of the challenge library; SmartSEM has no call that lists
    them) and the tasks recorded on each."""
    sem = mlm3()
    from mlm3.sem.api import STUBS
    from mlm3.sem.score import S2_TASKS, S3_TASKS
    tasks = {}
    for name, spec in {**S2_TASKS, **S3_TASKS}.items():
        tasks.setdefault(spec["specimen"], []).append(name)
    return [{"name": n, "stub_mm": list(xy), "tasks": sorted(tasks.get(n, []))} for n, xy in STUBS.items()]


def open_session(task: str, seed: int, backend: str, port: int | None = None):
    """A challenge session on exactly this backend (and this twin). Raises SemOffline if it does not answer."""
    sem = mlm3()
    if backend == HARNESS:
        return sem.Session(task, seed, backend="harness")
    if backend != EDMORE:
        raise ValueError("backend must be one of: %s" % ", ".join(BACKENDS))
    st = status(EDMORE, port=port)
    if not st["ok"]:
        raise SemOffline(st["error"])
    host, port = address(port)
    return sem.Session(task, seed, backend="edmore", host=host, port=port)
