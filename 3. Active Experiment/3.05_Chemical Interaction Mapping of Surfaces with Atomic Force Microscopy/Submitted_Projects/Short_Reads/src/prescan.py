"""P7: fast tunnelling-current prescan, then the P5 settled scan with the rest of the budget.

Idea (user): the simulated current has no instrument lag. Once Z has settled, a
current-only raster costs almost nothing and gives a full-resolution map of
where the near-surface structure is. Here it serves as a regression prior for
the near-surface Δf planes, blurred to each height's footprint (see layered.py).

Sequence, all costs charged to the same budget:
  reset at the top corner → settle down to z_pre → m×m current raster with a short
  dwell → settle back to the top → P5 scan (transient-corrected, settled layers).
No reference data are read here.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from transient import Corrected, Simulator, DATA, build, fingerprint, plan, ROOT
from density_scan import schedule, TOL
from dwell_sweep import design

OUT = ROOT / "reports" / "prescan"
BLUR_A = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0)


def settle(sim, x, y, z_from, z_to, tau, tol):
    """Move and wait long enough for the exponential Z stage to be within tol."""
    wait = tau * math.log1p(abs(z_to - z_from) / tol)
    return sim.measure(x, y, z_to, wait), wait


def scan(sim, axes, seconds, tol=TOL, m=64, current_dwell=1e-4, z_pre=None):
    positions = plan(axes)
    n = len(positions) // len(axes[2])
    tau = sim.get_settings().z_settling_tau_s
    y0, x0, ztop = positions[0]
    z_pre = axes[2][0] if z_pre is None else z_pre
    sim.reset(x0, y0, ztop)
    g = (np.linspace(axes[0][0], axes[0][-1], m), np.linspace(axes[1][0], axes[1][-1], m))
    _, w_down = settle(sim, g[1][0], g[0][0], ztop, z_pre, tau, tol)
    current = np.empty((m, m))
    for i, yy in enumerate(g[0]):
        cols = range(m) if i % 2 == 0 else range(m - 1, -1, -1)
        for j in cols:
            current[i, j] = sim.measure(g[1][j], yy, z_pre, current_dwell).current_na
    first, w_up = settle(sim, x0, y0, z_pre, ztop, tau, tol)
    overhead = w_down + w_up + m * m * current_dwell
    waits, dwell = schedule(axes[2][::-1], tau, n, seconds - overhead, tol)
    corrected = Corrected(sim)
    corrected.previous = first
    values = []
    for i, (y, x, z) in enumerate(positions):
        if i % n == 0 and waits[i // n]:
            corrected.previous = sim.measure(x, y, z, waits[i // n])
        r = corrected(x, y, z, dwell)
        values.append([y, x, z, r.frequency_shift_hz, corrected.raw[-1], r.time_s])
    np.testing.assert_allclose(values[-1][-1], seconds, rtol=1e-9)
    return dict(rows=np.array(values), current=current, gy=g[0], gx=g[1], z_pre=z_pre,
                overhead=overhead, wait=waits.sum(), dwell=dwell, calls=sim.measurement_count)


def covariates(data):
    """Candidate regressors: log|I| from the prescan, blurred by each footprint in BLUR_A."""
    logi = np.log(np.abs(data["current"]) + 1e-6)
    step = data["gy"][1] - data["gy"][0]
    return [RegularGridInterpolator((data["gy"], data["gx"]),
                                    gaussian_filter(logi, s / step, mode="nearest") if s else logi)
            for s in BLUR_A]


JOBS = [(8, 8, 12.8), (16, 16, 12.8), (16, 32, 25.6)]


def jobs(cache):
    root = cache / fingerprint([ROOT / "src/prescan.py", ROOT / "src/transient.py", ROOT / "src/density_scan.py",
                                ROOT / "src/acquisition.py", ROOT / "TipVoxel/probe_dynamics.py",
                                ROOT / "TipVoxel/TipVoxel_API.py", ROOT / "TipVoxel/TipVoxel_1_1.py"])
    root.mkdir(exist_ok=True)
    return [(root / f"prescan-{ny}-{nx}-{b}.npz", ny, nx, b) for ny, nx, b in JOBS]


def run(args):
    cache, native, path, ny, nx, budget = args
    if path.exists():
        return
    axes = tuple(np.linspace(a[0], a[-1], k) for a, k in zip(native, (ny, nx)))
    axes += (design(budget, 16, native)[0][2],)
    with Simulator(DATA) as sim:
        reader = copy(sim._reader)
        reader.h5 = {k: np.load(cache / (k + ".npy"), mmap_mode="r") for k in ("FrequencyShift", "Current")}
        sim._reader.point = reader.point
        data = scan(sim, axes, budget)
        reader.h5.clear()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print(path.name, f"overhead {data['overhead']:.3f} s, dwell {1000*data['dwell']:.3f} ms", flush=True)


if __name__ == "__main__":
    cache, native, _ = build()
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, [(cache, native, *j) for j in jobs(cache)]))
