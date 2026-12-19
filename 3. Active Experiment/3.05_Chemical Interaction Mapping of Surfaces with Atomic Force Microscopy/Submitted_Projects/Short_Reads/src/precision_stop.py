"""P15: scan until a requested precision is reached (user's idea), instead of a fixed budget.

Input: target half-width (meV) of the self-calibrated 95 % whole-curve band on U.
Rounds share one simulator session and reuse every earlier reading:
  round 1: 9×9 sites on each of the 16 layers
  round 2: densify to 17×17 (new sites only)        nested dyadic grids
  round 3: densify to 33×33 (new sites only)
  round 4: repeat all 33×33 sites once; readings at a site are averaged
After each round: wide GP per layer → LOO cross-layer correlation → correlated MC band
(P14). Stop at the first round whose mean band half-width ≤ target. No reference data
are used for the decision; ``evaluate_rounds`` scores every round afterwards.
"""
import csv
import math
from copy import copy
from pathlib import Path

import numpy as np

from active_eval import rms, split, grid
from confidence import loo_correlation, band
from dwell_sweep import design
from full_reference import build, fingerprint
from layered import targets
from noise_study import Noisy
from pipeline import reconstruct
from transient import Corrected, Simulator, DATA, ROOT
from density_scan import TOL

OUT = ROOT / "reports" / "precision"
GRIDS = (9, 17, 33)
DWELL = 2e-3
RUNS = [(0.01, 0), (0.01, 1), (0.05, 0)]
TARGETS = (4.0, 3.0, 2.0, 1.5, 1.2, 1.0)


def nested_new(n_prev, n, lat):
    """Sites of the n×n grid that are not on the n_prev×n_prev grid (serpentine order)."""
    g = [np.linspace(a[0], a[-1], n) for a in lat]
    old = set()
    if n_prev:
        step = (n - 1) // (n_prev - 1)
        old = {(i, j) for i in range(0, n, step) for j in range(0, n, step)}
    pts = []
    for i in range(n):
        cols = range(n) if i % 2 == 0 else range(n - 1, -1, -1)
        pts += [(g[0][i], g[1][j]) for j in cols if (i, j) not in old]
    return np.array(pts)


def session(sim, native, heights):
    """Run all rounds; yield (round label, cumulative seconds, rows) after each."""
    tau = sim.get_settings().z_settling_tau_s
    lat = native[:2]
    order = list(range(len(heights)))[::-1]
    sim.reset(lat[1][0], lat[0][0], heights[-1])
    corrected = Corrected(sim)
    corrected.previous = sim.get_history()[-1]
    rows, z_now = [], heights[-1]
    plans = [(f"{n}x{n}", nested_new(p, n, lat)) for p, n in zip((0,) + GRIDS[:-1], GRIDS)]
    plans.append(("33x33 x2", nested_new(0, GRIDS[-1], lat)))
    for label, pts in plans:
        for k in order:
            h = heights[k]
            if h != z_now:
                corrected.previous = sim.measure(pts[0][1], pts[0][0], h, tau * math.log1p(abs(h - z_now) / TOL))
                z_now = h
            for y, x in pts:
                r = corrected(x, y, h, DWELL)
                rows.append([y, x, h, r.frequency_shift_hz, corrected.raw[-1], r.time_s])
        yield label, sim.elapsed_time_s, np.array(rows)


def average_repeats(rows):
    """Average repeated readings at the same (y, x, z)."""
    key = np.round(rows[:, :3], 9)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    out = np.zeros((len(uniq), 6))
    out[:, :3] = uniq
    for c in (3, 4, 5):
        out[:, c] = np.bincount(inv.ravel(), rows[:, c]) / np.bincount(inv.ravel())
    return out


def floor_change(rows, coarse_rows, q, native, params):
    """|U(current) − U(previous densification)| per point: a data-only proxy for the
    systematic interpolation error that LOO cannot see (zero if no previous grid)."""
    from scipy.interpolate import PchipInterpolator
    from active_eval import invert, MEV
    z = native[2]
    if coarse_rows is None:
        return 0.0
    out = []
    for r in (rows, coarse_rows):
        h, m, _ = reconstruct(average_repeats(r), q)
        out.append(invert(z * 1e-10, PchipInterpolator(h, m, axis=1)(z), *params)[1] / MEV)
    # Whole-curve floor: each column's largest change over z, applied along that column.
    return np.abs(out[0] - out[1]).max(axis=1, keepdims=True)


def decide(rows, native, params, coarse_rows=None, n_map=20):
    """Mean whole-curve half-width (meV) on a map grid, floored by the last densification
    change. No reference data."""
    y, x, _ = native
    ids = np.linspace(0, 199, n_map).round().astype(int)
    q = np.array(np.meshgrid(y[ids], x[ids], indexing="ij")).reshape(2, -1).T
    avg = average_repeats(rows)
    h, mean, sd = reconstruct(avg, q)
    R, _ = loo_correlation(avg)
    _, s, curve = band(h, mean, sd, R, native, params, n_mc=48)
    hw = np.maximum(curve * s, floor_change(rows, coarse_rows, q, native, params))
    return float(hw.mean()), R


def jobs(cache):
    root = cache / fingerprint([Path(__file__), ROOT / "src/transient.py", ROOT / "src/noise_study.py",
                                ROOT / "TipVoxel/probe_dynamics.py"])
    root.mkdir(exist_ok=True)
    return [(root / f"precision-{s}-{seed}.npz", s, seed) for s, seed in RUNS]


def run(cache, native, params, path, noise, seed):
    if path.exists():
        return
    heights = design(25.6, 16, native)[0][2]
    out = {}
    with Simulator(DATA) as sim:
        reader = copy(sim._reader)
        reader.h5 = {k: np.load(cache / (k + ".npy"), mmap_mode="r") for k in ("FrequencyShift", "Current")}
        sim._reader.point = reader.point
        for i, (label, t, rows) in enumerate(session(Noisy(sim, noise, seed), native, heights)):
            out[f"rows{i}"], out[f"t{i}"], out[f"label{i}"] = rows, t, label
            print(path.name, label, round(t, 3), len(rows), flush=True)
        reader.h5.clear()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)


def evaluate_rounds(cache, native, params):
    y, x, z = native
    ids = np.arange(2, 200, 5)
    ij = grid([ids, ids])[split(ids)[2].ravel()]
    q = np.column_stack([y[ij[:, 0]], x[ij[:, 1]]])
    _, u_smooth = targets(cache, native, params, ij)
    per_round, stops = [], []
    for path, noise, seed in jobs(cache):
        with np.load(path) as d:
            rounds = [(str(d[f"label{i}"]), float(d[f"t{i}"]), d[f"rows{i}"]) for i in range(len(GRIDS) + 1)]
        for i, (label, t, rows) in enumerate(rounds):
            # previous densification = the last round with a coarser grid (repeat round → 17×17)
            prev = None if i == 0 else rounds[min(i - 1, len(GRIDS) - 2)][2]
            hw, R = decide(rows, native, params, prev)
            avg = average_repeats(rows)
            h, mean, sd = reconstruct(avg, q)
            u, s, curve = band(h, mean, sd, loo_correlation(avg)[0], native, params, n_mc=48)
            err = u - u_smooth
            eff = np.maximum(curve * s, floor_change(rows, prev, q, native, params))
            per_round.append(dict(noise_Hz=noise, seed=seed, round=label, seconds=round(t, 3),
                                  readings=len(rows), predicted_halfwidth_meV=round(hw, 4),
                                  actual_smooth_meV=round(rms(err), 4),
                                  curve_coverage_LOO_only=round(float(np.mean(np.all(np.abs(err) <= curve * s, axis=1))), 4),
                                  actual_curve_coverage=round(float(np.mean(np.all(np.abs(err) <= eff, axis=1))), 4)))
            print(per_round[-1], flush=True)
        for target in TARGETS:
            hit = next((r for r in per_round if r["noise_Hz"] == noise and r["seed"] == seed
                        and r["predicted_halfwidth_meV"] <= target), None)
            stops.append(dict(noise_Hz=noise, seed=seed, target_meV=target,
                              stopped_after=hit["round"] if hit else "not reached",
                              seconds=hit["seconds"] if hit else "",
                              actual_smooth_meV=hit["actual_smooth_meV"] if hit else "",
                              actual_curve_coverage=hit["actual_curve_coverage"] if hit else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("rounds.csv", per_round), ("stops.csv", stops)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    cache, native, params = build()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, *zip(*[(cache, native, params, *j) for j in jobs(cache)])))
    evaluate_rounds(cache, native, params)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader((OUT / "rounds.csv").open()))
    fig, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    for (noise, seed), c in zip(sorted({(r["noise_Hz"], r["seed"]) for r in rows}), ("C0", "C1", "C3")):
        sel = [r for r in rows if (r["noise_Hz"], r["seed"]) == (noise, seed)]
        t = [float(r["seconds"]) for r in sel]
        ax.plot(t, [float(r["predicted_halfwidth_meV"]) for r in sel], "o-", color=c,
                label=f"predicted band, {noise} Hz seed {seed}")
        ax.plot(t, [float(r["actual_smooth_meV"]) for r in sel], "s--", color=c, alpha=.6,
                label=f"actual RMSE, {noise} Hz seed {seed}")
    ax.set(xscale="log", xlabel="simulated time used (s)", ylabel="meV",
           title="scan-until-precision: predicted 95% half-width vs actual error")
    ax.legend(fontsize=7)
    fig.savefig(OUT / "time_vs_precision.png", dpi=140)
