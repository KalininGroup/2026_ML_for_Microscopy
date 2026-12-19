"""P10: tunnelling current as a gap gauge to correct Z drift.

TipVoxel's drift is a constant velocity: actual = commanded + v·t (t from reset).
The scan never sees the actual height. Gauge (all reads charged to the budget):

  1. after the 64×64 current prescan at z=0, read 8×8 sites at z = 0, 0.2, …, 1.2 Å
     → a per-site calibration curve ln I_i(z) (no single-κ assumption);
  2. run the P5 settled scan (top-down, ends at z=0);
  3. re-read the same 8×8 sites at z=0 and invert each site's curve → Δz_i;
  4. v̂ = median(Δz_i) / (t_end − t_start); corrected z = commanded + v̂·t.

Positive drift is used so the tip never leaves the data volume; every method,
including the no-drift control, uses the same heights with the top layer at 29 Å.
"""
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np

from density_scan import schedule, TOL
from dwell_sweep import design
from full_reference import build, fingerprint
from layered import score, test_columns
from prescan import settle
from transient import Corrected, Simulator, DATA, ROOT, plan

OUT = ROOT / "reports" / "drift"
RATES = (0.0, 0.01, 0.03)          # Å/s
CAL = np.round(np.arange(0, 1.21, 0.2), 3)   # calibration heights, Å
TOP = 29.0
ZMIN = 0.8                         # range measured by every run (max drift 0.77 Å)


def gauge_sites(axes, n=8):
    g = [np.linspace(a[0] + 1, a[-1] - 1, n) for a in axes[:2]]
    return np.array(np.meshgrid(*g, indexing="ij")).reshape(2, -1).T


def read_current(sim, sites, z, dwell=1e-4):
    return np.array([sim.measure(x, y, z, dwell).current_na for y, x in sites])


def scan(sim, axes, seconds, tol=TOL, m=64, current_dwell=1e-4):
    positions = plan(axes)
    n = len(positions) // len(axes[2])
    tau = sim.get_settings().z_settling_tau_s
    y0, x0, ztop = positions[0]
    sites = gauge_sites(axes)
    sim.reset(x0, y0, ztop)
    settle(sim, x0, y0, ztop, 0.0, tau, tol)
    gy, gx = np.linspace(axes[0][0], axes[0][-1], m), np.linspace(axes[1][0], axes[1][-1], m)
    current = np.empty((m, m))
    for i, yy in enumerate(gy):                    # P7 prescan raster, serpentine
        for j in (range(m) if i % 2 == 0 else range(m - 1, -1, -1)):
            current[i, j] = sim.measure(gx[j], yy, 0.0, current_dwell).current_na
    t_start = sim.elapsed_time_s
    curves = []
    for k, zc in enumerate(CAL):
        if k:
            settle(sim, *sites[0][::-1], CAL[k - 1], zc, tau, tol)
        curves.append(np.log(read_current(sim, sites, zc, current_dwell)))
    curves = np.array(curves)                      # (len(CAL), sites), decreasing in z
    settle(sim, x0, y0, CAL[-1], ztop, tau, tol)
    reserve = len(sites) * current_dwell
    waits, dwell = schedule(axes[2][::-1], tau, n, seconds - (sim.elapsed_time_s) - reserve, tol)
    corrected = Corrected(sim)
    corrected.previous = sim.get_history()[-1]
    values = []
    for i, (y, x, z) in enumerate(positions):
        if i % n == 0 and waits[i // n]:
            corrected.previous = sim.measure(x, y, z, waits[i // n])
        r = corrected(x, y, z, dwell)
        values.append([y, x, z, r.frequency_shift_hz, corrected.raw[-1], r.time_s])
    i2 = read_current(sim, sites, 0.0, current_dwell)
    t_end = sim.elapsed_time_s
    np.testing.assert_allclose(t_end, seconds, rtol=1e-9)
    li = np.log(i2)
    dz = np.array([np.interp(-li[j], -curves[:, j], CAL) for j in range(len(sites))])
    v_hat = float(np.median(dz) / (t_end - t_start))
    two_kappa = (curves[0] - curves[-1]) / CAL[-1]
    return dict(rows=np.array(values), v_hat=v_hat, two_kappa=float(np.median(two_kappa)),
                dz_sites=dz, t_start=t_start, t_end=t_end, dwell=dwell,
                current=current, gy=gy, gx=gx, waits=waits)


def heights(budget, native):
    h = design(budget, 16, native)[0][2].copy()
    h[-1] = TOP
    return h


def jobs(cache):
    root = cache / fingerprint([Path(__file__), ROOT / "src/density_scan.py", ROOT / "src/transient.py",
                                ROOT / "TipVoxel/probe_dynamics.py", ROOT / "TipVoxel/TipVoxel_API.py"])
    root.mkdir(exist_ok=True)
    return [(root / f"drift-{v}.npz", v) for v in RATES]


def run(args):
    cache, native, path, v = args
    if path.exists():
        return
    axes = (np.linspace(native[0][0], native[0][-1], 16), np.linspace(native[1][0], native[1][-1], 32),
            heights(25.6, native))
    with Simulator(DATA, drift_velocity_a_per_s=(0.0, 0.0, v)) as sim:
        reader = copy(sim._reader)
        reader.h5 = {k: np.load(cache / (k + ".npy"), mmap_mode="r") for k in ("FrequencyShift", "Current")}
        sim._reader.point = reader.point
        data = scan(sim, axes, 25.6)
        reader.h5.clear()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print(path.name, "v_hat", data["v_hat"], flush=True)


def corrected_rows(rows, v):
    """Shift each layer to its mean drift-corrected height (layer spread ≤ v × layer time)."""
    out = rows.copy()
    actual = rows[:, 2] + v * rows[:, 5]
    for h in np.unique(rows[:, 2]):
        sel = rows[:, 2] == h
        out[sel, 2] = actual[sel].mean()
    return out


def evaluate(cache, native, params):
    results = []
    for path, v in jobs(cache):
        with np.load(path) as d:
            rows, v_hat = d["rows"], float(d["v_hat"])
            kappa, dzs = float(d["two_kappa"]), d["dz_sites"]
        for label, vv in (("no correction", 0.0), ("current gauge (P10)", v_hat), ("oracle drift", v)):
            s = score(corrected_rows(rows, vv), cache, native, params, test_columns(), variant="wide",
                      zmin=ZMIN)
            results.append(dict(drift_A_per_s=v, total_drift_A=round(v * 25.6, 3), method=label,
                                v_used=round(vv, 6), two_kappa_per_A=round(kappa, 3),
                                dz_site_spread_A=round(float(np.std(dzs)), 5),
                                **{k: round(val, 4) for k, val in s.items()}))
            print(results[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "drift.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    cache, native, params = build()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, [(cache, native, *j) for j in jobs(cache)]))
    evaluate(cache, native, params)
