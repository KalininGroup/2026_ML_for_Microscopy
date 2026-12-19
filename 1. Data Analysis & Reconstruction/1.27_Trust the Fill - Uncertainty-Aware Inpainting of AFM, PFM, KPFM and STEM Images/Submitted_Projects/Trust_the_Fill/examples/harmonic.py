"""Harmonic continuation of all gaps with measured pixels held fixed (issue #16).

Point a method at ``examples.harmonic:predict``. Every parameter lives in
``params`` (see ``DEFAULTS``).

Model
    The fill u solves the discrete Laplace equation Δu = 0 (5-point stencil)
    on every missing pixel. Boundary conditions:

    * Dirichlet: every measured pixel keeps its value (x.mask False).
    * Neumann at the image border: a stencil arm that would leave the image
      is dropped, i.e. zero normal derivative. No values outside the image
      are invented.

    Equivalently u minimises the Dirichlet energy sum |grad u|^2 over the
    missing pixels. Each missing pixel is the mean of its in-image
    neighbours. The discrete maximum principle holds: the fill stays inside
    the [min, max] of the measurements, so there is no overshoot at steps,
    but steps are smeared across the hole.

Cases
    Interior holes (not touching the border) reproduce any linear ramp
    exactly. Rows or columns that are entirely missing are filled between
    the measured rows (columns) on either side; where such a row meets the
    left/right border the zero-flux condition bends a ramp along the row,
    an error that decays by about 2 - sqrt(3) per pixel away from the
    border. A gap that touches the border (e.g. a cutoff block) has
    measurements on one side only: every filled row keeps the mean of the
    last measured row and the profile flattens with depth, high spatial
    frequencies first. There is no extrapolation of trends. Every
    4-connected gap touches a measurement unless the whole image is
    missing, which raises ValueError.

Solver
    One sparse symmetric positive definite system over all missing pixels,
    solved directly with ``scipy.sparse.linalg.spsolve`` (SuperLU) in
    float64, in units standardised by mean and standard deviation of the
    visible pixels. Deterministic, no iteration limit.

Solver failure
    The solve is accepted when it raises nothing, the result is finite and
    the max-norm residual |Au - b| is at most ``max_residual`` (standardised
    units). Otherwise the whole image falls back to
    ``trustfill.reference:axes`` for the same input and the metadata report
    ``solver_ok: false`` with ``fallback_reason`` ("error", "nonfinite" or
    "residual"). The case does not fail, so it stays comparable.

Metadata
    ``solver_ok``, ``fallback_reason``, ``residual``, ``n_unknowns``,
    ``solve_s`` (assembly, solve and residual check), ``overshoot_pixels``
    (filled pixels outside the visible [min, max] by more than 1e-9 of the
    visible range) and ``overshoot_max`` (in visible ranges). Overshoot is
    expected to be zero; it is reported so that a violated maximum
    principle would be visible.

Nothing besides ``x`` is read; the result is deterministic.
"""

import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from trustfill.api import Input, Prediction
from trustfill.reference import axes

DEFAULTS = {"max_residual": 1e-6}

_SHIFTS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def laplace_system(f: np.ndarray, mask: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
    """5-point Laplace system A u = b on the missing pixels (row-major order).

    Row p: (number of in-image neighbours) u_p - sum of missing neighbours
    = sum of measured neighbour values. Border arms are dropped (Neumann).
    """
    h, w = mask.shape
    index = np.full(mask.shape, -1, dtype=np.int64)
    rows, cols = np.nonzero(mask)
    n = rows.size
    index[rows, cols] = np.arange(n)
    diagonal = np.zeros(n)
    b = np.zeros(n)
    off_rows, off_cols = [], []
    for dy, dx in _SHIFTS:
        ny, nx = rows + dy, cols + dx
        inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        p = np.flatnonzero(inside)
        ny, nx = ny[inside], nx[inside]
        diagonal[p] += 1.0
        q = index[ny, nx]
        free = q >= 0
        off_rows.append(p[free])
        off_cols.append(q[free])
        np.add.at(b, p[~free], f[ny[~free], nx[~free]])
    off_rows = np.concatenate(off_rows)
    off_cols = np.concatenate(off_cols)
    a = sparse.coo_matrix(
        (
            np.concatenate([diagonal, -np.ones(off_rows.size)]),
            (np.concatenate([np.arange(n), off_rows]), np.concatenate([np.arange(n), off_cols])),
        ),
        shape=(n, n),
    ).tocsr()
    return a, b


def harmonic_fill(f: np.ndarray, mask: np.ndarray, max_residual: float) -> tuple[np.ndarray, dict]:
    """Solve Δu = 0 on mask with u = f elsewhere. Returns (u, info); u is None on failure."""
    start = time.perf_counter()
    n = int(mask.sum())
    u = np.array(f, dtype=np.float64)
    info = {"solver_ok": True, "fallback_reason": None, "residual": 0.0, "n_unknowns": n}
    if n:
        a, b = laplace_system(u, mask)
        try:
            solution = np.asarray(spsolve(a.tocsc(), b), dtype=np.float64)
        except Exception:  # noqa: BLE001 - any solver failure triggers the documented fallback
            info.update(solver_ok=False, fallback_reason="error", residual=None)
        else:
            if not np.isfinite(solution).all():
                info.update(solver_ok=False, fallback_reason="nonfinite", residual=None)
            else:
                info["residual"] = float(np.max(np.abs(a @ solution - b)))
                if not info["residual"] <= max_residual:
                    info.update(solver_ok=False, fallback_reason="residual")
                else:
                    u[mask] = solution
    info["solve_s"] = time.perf_counter() - start
    return (u if info["solver_ok"] else None), info


def predict(x: Input) -> Prediction:
    params = {**DEFAULTS, **x.config}
    mask = np.asarray(x.mask, dtype=bool)
    visible = x.image[~mask].astype(np.float64)
    if not visible.size:
        raise ValueError("harmonic requires visible measurements")
    centre = float(visible.mean())
    spread = float(visible.std())
    if not np.isfinite(spread) or spread <= 0:
        spread = 1.0
    f = np.where(mask, 0.0, (x.image.astype(np.float64) - centre) / spread)
    u, info = harmonic_fill(f, mask, float(params["max_residual"]))
    if u is None:
        mean = axes(x).mean.astype(np.float64)
    else:
        mean = u * spread + centre
    mean[~mask] = x.image[~mask]
    low, high = float(visible.min()), float(visible.max())
    span = (high - low) or 1.0
    filled = mean[mask]
    excess = np.maximum(filled - high, low - filled) / span
    info["overshoot_pixels"] = int(np.sum(excess > 1e-9))
    info["overshoot_max"] = float(max(excess.max(initial=0.0), 0.0))
    info["max_residual"] = float(params["max_residual"])
    return Prediction(mean=mean, metadata=info)
