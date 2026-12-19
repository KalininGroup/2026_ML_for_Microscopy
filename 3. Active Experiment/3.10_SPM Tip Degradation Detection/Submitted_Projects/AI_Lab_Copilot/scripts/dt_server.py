"""Speed up the DTMicroscope AFM twin, and start its server.

Two upstream costs, fixed by ``patch_artefacts()``:

1. ``afm_artefacts.PI_trace`` (behind ``real_PID`` / ``real_PI``) is a pure-Python loop doing
   ``np.roll`` and ``np.sum`` on the integral buffer per sample: 256 lines x 4000 samples take
   10-20 s per image. Replaced by a numba ring buffer with a running sum: same output, ~40x faster.
2. The numba tip-convolution kernel ``scanning`` is compiled without ``cache=True``, so every new
   process (server, notebook kernel) spends ~5 s compiling it on first use. Re-jitted with an
   on-disk cache: only the very first run on a PC pays the compile.

Server (repo root, env activated):  python scripts/dt_server.py
It also replaces the ``run_server_afm`` entry point, which needs ``nohup`` and fails on Windows.

Notebook or script calling the artefact functions directly:
    import dt_server; dt_server.patch_artefacts()     # with scripts/ on sys.path
"""
import numba
import numpy as np

from DTMicroscope.base import afm, afm_artefacts
from dt_feedback import pi_trace_fast   # lives there so dt_feedback imports without DTMicroscope


def check_equivalence(upstream_pi_trace) -> None:
    """Fail fast if the fast loop drifts from upstream (e.g. after a DTMicroscope update)."""
    rng = np.random.default_rng(0)
    trace = np.cumsum(rng.normal(0, 1e-9, 4000))
    for P, I, dz in ((0.0, 10.0, 5e-9), (0.5, 50.0, 0.0), (0.0, 0.5, 1e-8)):
        ref = upstream_pi_trace(trace, P, I, 40, dz)
        assert np.allclose(pi_trace_fast(trace, P, I, 40, dz), ref, rtol=0, atol=1e-15), (P, I, dz)


def patch_artefacts() -> None:
    """Swap in the fast PID loop and a disk-cached tip kernel, in this process. Idempotent."""
    if afm_artefacts.PI_trace is not pi_trace_fast:
        check_equivalence(afm_artefacts.PI_trace)
        # ponytail: monkeypatch, since real_PI looks PI_trace up in its module at call time.
        # Drop it once upstream DTMicroscope ships a fast PI_trace.
        afm_artefacts.PI_trace = pi_trace_fast
    scanning = afm_artefacts.scanning
    if not getattr(scanning, "targetoptions", {}).get("cache"):
        cached = numba.njit(parallel=True, cache=True)(scanning.py_func)
        # afm.py did `from afm_artefacts import *`, so it holds its own reference: patch both.
        afm_artefacts.scanning = afm.scanning = cached
    afm_artefacts.scanning(np.random.rand(32, 32), afm_artefacts.real_tip(r_tip=0.1))  # load or compile


if __name__ == "__main__":
    from DTMicroscope.server import server_afm

    patch_artefacts()
    print("fast PID loop and cached tip kernel active (equivalence check passed)")
    server_afm.main_server()
