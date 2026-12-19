"""Fixed-budget policies for TipVoxel, in Å, Hz, nA and simulated seconds."""
from pathlib import Path
from contextlib import ExitStack
import sys

import numpy as np

# Upstream uses absolute imports between its own modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "TipVoxel"))
from TipVoxel_API import Simulator
from TipVoxel_1_1 import CleanDataReader


def _axes(axes):
    axes = tuple(np.asarray(a, dtype=float) for a in axes)
    if len(axes) != 3 or any(
        a.ndim != 1 or not a.size or not np.isfinite(a).all()
        or np.any(np.diff(a) <= 0) for a in axes
    ):
        raise ValueError("Expected finite, strictly increasing (y,x,z) axes")
    return axes


def plan(axes, strategy="grid", seed=0):
    """Produce (n,3) commanded (y,x,z) without accessing any signal data.

    Grid sweeps XY planes in descending Z. Consecutive commands differ along
    just one axis. Stratified jitter uses one point per equal-volume cell in
    the same order. Random sampling uses independent uniform draws in order.
    """
    y, x, z = _axes(axes)
    shape = np.array([len(y), len(x), len(z)])
    if strategy == "random":
        return np.random.default_rng(seed).uniform(
            [y[0], x[0], z[0]], [y[-1], x[-1], z[-1]], (shape.prod(), 3)
        )
    if strategy not in {"grid", "stratified"}:
        raise ValueError(f"Unknown sampling policy: {strategy}")
    indices = np.arange(shape.prod()).reshape(len(z), len(y), len(x))
    indices[:, 1::2] = indices[:, 1::2, ::-1].copy()
    indices[1::2] = indices[1::2, ::-1, ::-1].copy()
    iz, iy, ix = np.unravel_index(indices.ravel(), indices.shape)
    iz = len(z) - 1 - iz
    if strategy == "grid":
        return np.column_stack((y[iy], x[ix], z[iz]))
    cells = np.column_stack((iy, ix, iz))
    fractions = (cells + np.random.default_rng(seed).random(cells.shape)) / shape
    return [y[0], x[0], z[0]] + fractions * [np.ptp(a) for a in (y, x, z)]


def acquire(path, axes, dwell_s, mode="dynamic", strategy="grid", seed=0, *, budget_s=None,
            signal_cache=None):
    """Return rows (command_y, command_x, command_z, Δf, I, cumulative time).

    Reset at the upper corner (min y, min x, max z) of the requested region.
    No free reset reading or internal diagnostics are returned. In equilibrium
    mode the time column is a nominal dwell cost for comparison only.
    """
    axes = _axes(axes)
    if not np.isfinite(dwell_s) or dwell_s <= 0:
        raise ValueError("dwell_s must be finite and positive")
    n = int(np.prod([len(a) for a in axes]))
    if budget_s is not None and (
        not np.isfinite(budget_s) or n * dwell_s > np.nextafter(float(budget_s), np.inf)
    ):
        raise ValueError("Invalid or insufficient time budget for complete plan")
    if mode not in {"dynamic", "equilibrium"}:
        raise ValueError(f"Unknown acquisition mode: {mode}")
    rows = np.empty((n, 6))
    rows[:, :3] = plan(axes, strategy, seed)
    dynamic = mode == "dynamic"
    with ExitStack() as resources, (Simulator(path) if dynamic else CleanDataReader(path)) as instrument:
        if signal_cache is not None:
            # Preserve the official point lookup and dynamics. Only the backing
            # arrays change. Keep the original file handle intact for cleanup.
            from copy import copy
            reader = instrument._reader if dynamic else instrument
            mapped = copy(reader)
            mapped.h5 = {k: np.load(signal_cache/(k+".npy"), mmap_mode="r")
                         for k in ("FrequencyShift","Current")}
            resources.callback(mapped.h5.clear)
            for key, array in mapped.h5.items():
                if array.shape != reader.h5[key].shape or array.dtype != reader.h5[key].dtype:
                    raise ValueError("Incompatible cached volume")
            reader.point = mapped.point
        bounds = instrument.get_bounds() if dynamic else instrument.axes
        for key, a in zip("yxz", axes):
            if a[0] < bounds[key][0] or a[-1] > bounds[key][-1]:
                raise ValueError(f"{key} axis exceeds dataset bounds")
        if dynamic:
            instrument.reset(axes[1][0], axes[0][0], axes[2][-1])
        for i, row in enumerate(rows, 1):
            y, x, z = row[:3]
            if dynamic:
                r = instrument.measure(x, y, z, dwell_s)
                row[3:] = r.frequency_shift_hz, r.current_na, r.time_s
            else:
                r = instrument.point(x, y, z)
                row[3:] = r["FrequencyShift"], r["Current"], i * dwell_s
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite measurements")
    return rows
