"""P12: coarse scan → plan points/dwell per layer → main scan; compare with the uniform grid.

Online sequence in one simulator session (every read and wait is charged):
  reset at top → coarse 8×8 Δf at 4 layer heights, top-down, 16 sites read twice
  → settle to z=0, current prescan + ln I(z) calibration (as pipeline.py)
  → allocate.plan with the remaining budget → main scan, per-layer n×n grid and dwell
  → re-read current gauge.
The planner only sees coarse readings. Scoring uses pipeline.evaluate (validation-fitted
band scale, test split reported).
"""
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np

import allocate as al
from drift_study import CAL, gauge_sites, read_current, corrected_rows
from dwell_sweep import design
from full_reference import build, fingerprint
from noise_study import Noisy
from pipeline import acquire as uniform_acquire, evaluate
from prescan import settle
from transient import Corrected, Simulator, DATA, ROOT
from density_scan import TOL

OUT = ROOT / "reports" / "allocation"
COARSE_K = (11, 7, 4, 2)          # layer indices, top-down: 16.1, 6.5, 2.1, 0.53 Å
COARSE_N, COARSE_T, REPEAT = 8, 3e-3, 16
CONFIGS = [(25.6, 0.0, 0), (25.6, 0.01, 0), (25.6, 0.01, 1), (25.6, 0.05, 0), (25.6, 0.05, 1),
           (12.8, 0.0, 0), (12.8, 0.01, 0), (12.8, 0.01, 1), (12.8, 0.05, 0), (12.8, 0.05, 1)]
UNIFORM = {25.6: (16, 32), 12.8: (16, 16)}


def serpentine(n, axes):
    g = [np.linspace(a[0], a[-1], n) for a in axes]
    pts = []
    for i, y in enumerate(g[0]):
        for x in (g[1] if i % 2 == 0 else g[1][::-1]):
            pts.append((y, x))
    return np.array(pts)


def scan(sim, native, budget, params, heights, m=64, current_dwell=1e-4):
    tau = sim.get_settings().z_settling_tau_s
    lat = native[:2]
    top = heights[-1]
    sim.reset(lat[1][0], lat[0][0], top)
    corrected = Corrected(sim)
    corrected.previous = sim.get_history()[-1]
    coarse, repeats, z_now = {}, {}, top
    for k in COARSE_K:                                            # 1. coarse Δf
        h = heights[k]
        pts = serpentine(COARSE_N, lat)
        corrected.previous = settle(sim, pts[0][1], pts[0][0], z_now, h, tau, TOL)[0]
        z_now = h
        v = np.array([corrected(x, y, h, COARSE_T).frequency_shift_hz for y, x in pts])
        again = np.array([corrected(x, y, h, COARSE_T).frequency_shift_hz for y, x in pts[:REPEAT]])
        coarse[h], repeats[h] = (pts, v), (v[:REPEAT], again)
    settle(sim, lat[1][0], lat[0][0], z_now, 0.0, tau, TOL)       # 2. prescan + calibration
    gy, gx = (np.linspace(a[0], a[-1], m) for a in lat)
    current = np.empty((m, m))
    for i, y in enumerate(gy):
        for j in (range(m) if i % 2 == 0 else range(m - 1, -1, -1)):
            current[i, j] = sim.measure(gx[j], y, 0.0, current_dwell).current_na
    sites = gauge_sites(native)
    t_start = sim.elapsed_time_s
    curves = []
    for k, zc in enumerate(CAL):
        if k:
            settle(sim, *sites[0][::-1], CAL[k - 1], zc, tau, TOL)
        curves.append(np.log(read_current(sim, sites, zc, current_dwell)))
    curves = np.array(curves)
    order = list(range(len(heights)))[::-1]                       # 3. plan
    waits = [tau * math.log1p(abs(top - CAL[-1]) / TOL)] + [
        tau * math.log1p(abs(heights[a] - heights[b]) / TOL) for a, b in zip(order[:-1], order[1:])]
    remaining = budget - sim.elapsed_time_s - sum(waits) - len(sites) * current_dwell
    W = al.sensitivity(heights, native[2], params)
    profs = al.profiles(al.estimate(coarse, repeats, COARSE_T), heights)
    choice, objective, spent = al.plan(heights, profs, W, remaining)
    stretch = remaining / spent                                   # use leftover time as dwell
    rows, z_now = [], CAL[-1]
    for w, k in zip(waits, order):                                # 4. main scan
        n, t = choice[k]
        pts = serpentine(n, lat)
        corrected.previous = sim.measure(pts[0][1], pts[0][0], heights[k], w)
        for y, x in pts:
            r = corrected(x, y, heights[k], t * stretch)
            rows.append([y, x, heights[k], r.frequency_shift_hz, corrected.raw[-1], r.time_s])
    li = np.log(read_current(sim, sites, 0.0, current_dwell))      # 5. drift gauge
    dz = np.array([np.interp(-li[j], -curves[:, j], CAL) for j in range(len(sites))])
    t_end = sim.elapsed_time_s
    np.testing.assert_allclose(t_end, budget, rtol=1e-9)
    return dict(rows=np.array(rows), v_hat=float(np.median(dz) / (t_end - t_start)),
                current=current, gy=gy, gx=gx, choice=np.array(choice), stretch=stretch,
                objective=objective, coarse_s=t_start, calls=sim.measurement_count)


def jobs(cache):
    root = cache / fingerprint([Path(__file__), ROOT / "src/allocate.py", ROOT / "src/drift_study.py",
                                ROOT / "src/transient.py", ROOT / "src/pipeline.py", ROOT / "src/noise_study.py",
                                ROOT / "TipVoxel/probe_dynamics.py"])
    root.mkdir(exist_ok=True)
    return [(root / f"{kind}-{b}-{s}-{seed}.npz", kind, b, s, seed)
            for b, s, seed in CONFIGS for kind in ("uniform", "allocated")]


def run(args):
    cache, native, params, path, kind, budget, noise, seed = args
    if path.exists():
        return
    if kind == "uniform":
        data = uniform_acquire(cache, native, budget, UNIFORM[budget], 0.0, noise, seed)
        data = {k: data[k] for k in ("rows", "v_hat", "current", "gy", "gx", "calls")}
    else:
        heights = design(budget, 16, native)[0][2]
        with Simulator(DATA) as sim:
            reader = copy(sim._reader)
            reader.h5 = {k: np.load(cache / (k + ".npy"), mmap_mode="r") for k in ("FrequencyShift", "Current")}
            sim._reader.point = reader.point
            data = scan(Noisy(sim, noise, seed) if noise else sim, native, budget, params, heights)
            reader.h5.clear()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print(path.name, flush=True)


def main(score=True):
    cache, native, params = build()
    todo = [(cache, native, params, *j) for j in jobs(cache)]
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, todo))
    if not score:
        return
    results = []
    for path, kind, b, s, seed in jobs(cache):
        with np.load(path) as d:
            rows = corrected_rows(d["rows"], float(d["v_hat"]))
            choice = d["choice"].tolist() if "choice" in d.files else None
            sites = len(d["rows"])
        e = evaluate(dict(cache=cache, native=native, params=params, rows=rows))
        results.append(dict(seconds=b, noise_Hz=s, seed=seed, scan=kind, sites=sites,
                            val_smooth_meV=round(e["validation"]["smooth_meV"], 4),
                            test_smooth_meV=round(e["test"]["smooth_meV"], 4),
                            test_energy_meV=round(e["test"]["energy_meV"], 4),
                            test_near_meV=round(e["test"]["smooth_near_meV"], 4),
                            test_curve_coverage=round(e["test"]["curve_coverage_curve_scale"], 4),
                            test_curve_band_meV=round(e["test"]["curve_band_mean_meV"], 4),
                            plan=" ".join(f"{n}x{n}@{1000*t:g}" for n, t in choice) if choice else
                            f"{UNIFORM[b][0]}x{UNIFORM[b][1]} uniform"))
        print(results[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "allocation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
