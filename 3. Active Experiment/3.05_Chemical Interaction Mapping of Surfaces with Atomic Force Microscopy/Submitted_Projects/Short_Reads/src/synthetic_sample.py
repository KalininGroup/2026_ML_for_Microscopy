"""P13 (exploratory): run the whole pipeline on a synthetic sample with known truth.

The simulator's data arrays are replaced (as everywhere else in this project) by
memory-mapped volumes on the CoPc grid, here generated from an analytic potential:
  apex : Morse sum over a rotated 4-fold molecule (0.9 scale) plus one adatom
  bulk : −850 meV·exp(−z/5 Å) with a 2 % lateral tilt and a weak bowl
  Δf   : physics.forward of F = −∂U/∂z (finite amplitude, same k, f0, A as CoPc)
  I    : 0.01 nA · Σ exp(−2.2 (r − d0)) + 1e-4 nA
Volumes live in a scratch folder outside the repository (≈1 GB). Truth is known
exactly, so the score has no pixel-texture floor; the SJ approximation bias is
reported separately (truth vs SJ of the dense synthetic Δf).
"""
import argparse
import csv
from copy import copy
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

import apex_bulk as ab
import physics
from active_eval import split, grid, invert, MEV, rms
from drift_study import scan as gauge_scan, corrected_rows
from dwell_sweep import design
from full_reference import build
from noise_study import Noisy
from pipeline import reconstruct
from confidence import loo_correlation, band
from transient import Simulator, DATA
from run_experiment import ROOT

OUT = ROOT / "reports" / "synthetic"
D0, MORSE = 3.2, (25.0, 1.6, 3.4)


def atoms():
    mol = ab.phthalocyanine_like((0.0, 0.0), 0.9)
    t = np.deg2rad(20)
    rot = mol @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T + [8.0, 11.0]
    return np.vstack([rot, [[15.0, 4.0]]])


def columns(yy, xx, z):
    """Analytic apex, bulk (meV, zero at 30 Å) and current (nA, z-independent map at z=0)."""
    at = atoms()
    apex = np.zeros(yy.shape + (len(z),))
    cur = np.full(yy.shape, 1e-4)
    D, a, r0 = MORSE
    for py, px in at:
        lat = (yy - py) ** 2 + (xx - px) ** 2
        r = np.sqrt(lat[..., None] + (z + D0) ** 2)
        apex += D * ((1 - np.exp(-a * (r - r0))) ** 2 - 1)
        cur += 0.01 * np.exp(-2.2 * (np.sqrt(lat + D0 ** 2) - D0))
    apex -= apex[..., [int(np.argmin(abs(z - 30.0)))]]
    shape = 1 + 0.02 * ((xx - 10) - 0.5 * (yy - 10)) / 10 + 0.01 * (((xx - 10) ** 2 + (yy - 10) ** 2) / 100 - 0.5)
    bulk = (-850 * (np.exp(-z / 5) - np.exp(-30 / 5)))[None, None, :] * shape[..., None]
    return apex, bulk, cur


def current_volume(yy, xx, z):
    at = atoms()
    I = np.full(yy.shape + (len(z),), 1e-4, dtype=np.float32)
    for py, px in at:
        lat = (yy - py) ** 2 + (xx - px) ** 2
        r = np.sqrt(lat[..., None] + (z + D0) ** 2)
        I += (0.01 * np.exp(-2.2 * (r - D0))).astype(np.float32)
    return I


def build_volumes(folder, native, params, rows_per_chunk=2):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "FrequencyShift.npy").exists():
        return
    y, x, z = native
    shape = (len(y), len(x), len(z))
    df = np.lib.format.open_memmap(folder / "FrequencyShift.tmp.npy", "w+", np.float32, shape)
    cu = np.lib.format.open_memmap(folder / "Current.tmp.npy", "w+", np.float32, shape)
    # Forward on 0–40 Å, then crop: physics.forward assumes zero force past the last point,
    # which would put an artificial step into the last ~A of a 0–30 Å synthetic Δf.
    step = z[1] - z[0]
    zext = np.arange(len(z) + int(round(10 / step))) * step + z[0]
    for i0 in range(0, len(y), rows_per_chunk):
        yy, xx = np.meshgrid(y[i0:i0 + rows_per_chunk], x, indexing="ij")
        apex, bulk, _ = columns(yy, xx, zext)
        u = (apex + bulk) * MEV                                  # J
        force = -np.gradient(u, zext * 1e-10, axis=-1)           # N
        df[i0:i0 + rows_per_chunk] = physics.forward(zext * 1e-10, force, *params)[..., :len(z)].astype(np.float32)
        cu[i0:i0 + rows_per_chunk] = current_volume(yy, xx, z)
    df.flush(); cu.flush()
    del df, cu
    for k in ("FrequencyShift", "Current"):
        (folder / f"{k}.tmp.npy").replace(folder / f"{k}.npy")


def acquire(folder, native, budget, grid_yx, noise, seed):
    heights = design(budget, 16, native)[0][2]
    axes = (np.linspace(native[0][0], native[0][-1], grid_yx[0]),
            np.linspace(native[1][0], native[1][-1], grid_yx[1]), heights)
    with Simulator(DATA) as sim:
        reader = copy(sim._reader)
        reader.h5 = {k: np.load(folder / (k + ".npy"), mmap_mode="r") for k in ("FrequencyShift", "Current")}
        sim._reader.point = reader.point
        data = gauge_scan(Noisy(sim, noise, seed) if noise else sim, axes, budget)
        reader.h5.clear()
    return data


def main(folder):
    _, native, params = build()
    y, x, z = native
    build_volumes(folder, native, params)
    ids = np.arange(2, 200, 5)
    ij = grid([ids, ids])[split(ids)[2].ravel()]
    q = np.column_stack([y[ij[:, 0]], x[ij[:, 1]]])
    apex_t, bulk_t, _ = columns(q[:, 0], q[:, 1], z)
    u_true = apex_t + bulk_t
    df_dense = np.load(folder / "FrequencyShift.npy", mmap_mode="r")[tuple(ij.T)].astype(float)
    u_sj = invert(z * 1e-10, df_dense, *params)[1] / MEV
    n = 40
    mid = np.linspace(0, 199, n).round().astype(int)
    yy, xx = np.meshgrid(y[mid], x[mid], indexing="ij")
    apex_map, bulk_map, _ = columns(yy, xx, z)
    results = [dict(case="dense synthetic Δf → SJ (method bias only)", seconds="", grid="",
                    vs_truth_meV=round(rms(u_sj - u_true), 4), vs_dense_SJ_meV=0.0,
                    curve_coverage_vs_dense_SJ="", apex_err_near_meV="", apex_rms_near_meV="")]
    for budget, g, noise, seed in ((25.6, (16, 32), 0.0, 0), (25.6, (16, 32), 0.01, 0), (12.8, (16, 16), 0.01, 0)):
        data = acquire(folder, native, budget, g, noise, seed)
        rows = corrected_rows(data["rows"], data["v_hat"])
        h, mean, sd = reconstruct(rows, q)
        u, s, curve = band(h, mean, sd, loo_correlation(rows)[0], native, params, n_mc=48)
        hm, mm, _ = reconstruct(rows, np.column_stack([yy.ravel(), xx.ravel()]))
        um = (invert(z * 1e-10, PchipInterpolator(hm, mm, axis=1)(z), *params)[1] / MEV).reshape(n, n, -1)
        logi = np.log(np.abs(RegularGridInterpolator((data["gy"], data["gx"]), data["current"])(
            np.column_stack([yy.ravel(), xx.ravel()]))) + 1e-6).reshape(n, n)
        apex, _, _ = ab.ensemble(um, yy, xx, logi)
        near = z <= 3
        results.append(dict(case=f"pipeline, noise {noise} Hz", seconds=budget, grid=f"{g[0]}x{g[1]}",
                            vs_truth_meV=round(rms(u - u_true), 4), vs_dense_SJ_meV=round(rms(u - u_sj), 4),
                            curve_coverage_vs_dense_SJ=round(float(np.mean(np.all(np.abs(u - u_sj) <= curve * s, axis=1))), 4),
                            apex_err_near_meV=round(rms((apex - apex_map)[..., near]), 4),
                            apex_rms_near_meV=round(rms(apex_map[..., near]), 4)))
        print(results[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "synthetic.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    for r in results:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scratch", type=Path, default=Path.home() / "afm_synthetic",
                   help="folder for the ~1 GB synthetic volumes (outside the repo)")
    main(p.parse_args().scratch)
