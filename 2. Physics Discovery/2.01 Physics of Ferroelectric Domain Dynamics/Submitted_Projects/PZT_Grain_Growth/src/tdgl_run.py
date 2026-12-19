"""Python side of the C solver solver/tdgl.c: write the input, run it, read the frames."""
import os
import platform
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

SOLVER = Path(__file__).resolve().parents[1] / "solver" / "tdgl"
_LOCK = threading.Lock()      # runs are started from several threads; compile only once


def build():
    with _LOCK:
        _build()


def _build():
    src = SOLVER.with_suffix(".c")
    if not SOLVER.exists() or SOLVER.stat().st_mtime < src.stat().st_mtime:
        arch = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
        subprocess.run([os.environ.get("CC", "cc"), "-O3", arch, "-Wall", "-Wextra", "-o", str(SOLVER), str(src), "-lm"],
                       check=True)


def run(p0, gb, h, E, steps, dt=0.04, alpha=1.0, kappa=2.25, L=1.0, write_p=False, a=None, m=None, theta=0.0, seed=0):
    """a: local well depth factor, m: local field factor (both default 1), theta: thermal energy, seed: of the thermal noise. Return sign (frames, ny, nx) bool, and p (frames, ny, nx) float32 if write_p."""
    build()
    ny, nx = p0.shape
    nf = len(E)
    with tempfile.TemporaryDirectory() as d:
        fin, fout = os.path.join(d, "in.bin"), os.path.join(d, "out.bin")
        with open(fin, "wb") as f:
            f.write(np.array([nx, ny, nf, steps, int(write_p)], "<i4").tobytes())
            f.write(np.array([dt, alpha, kappa, L, theta], "<f8").tobytes())
            f.write(np.array([seed], "<u8").tobytes())
            f.write(np.ascontiguousarray(p0, "<f8").tobytes())
            f.write(np.ascontiguousarray(gb, "u1").tobytes())
            f.write(np.ascontiguousarray(h, "<f8").tobytes())
            f.write(np.ascontiguousarray(np.ones(p0.shape) if a is None else a, "<f8").tobytes())
            f.write(np.ascontiguousarray(np.ones(p0.shape) if m is None else m, "<f8").tobytes())
            f.write(np.ascontiguousarray(E, "<f8").tobytes())
        subprocess.run([str(SOLVER), fin, fout], check=True)
        raw = np.fromfile(fout, np.uint8)
    n = nx * ny
    per = n * (5 if write_p else 1)
    assert raw.size == nf * per, (raw.size, nf * per)
    raw = raw.reshape(nf, per)
    sign = raw[:, :n].reshape(nf, ny, nx).astype(bool)
    if not write_p:
        return sign
    p = raw[:, n:].copy().view("<f4").reshape(nf, ny, nx)
    return sign, p
