"""End-to-end 3.5 pipeline: one simulated experiment → potential, apex/bulk split, confidence.

    .venv/Scripts/python.exe src/pipeline.py --budget 25.6 --grid 16 32 [--drift 0.01] [--noise 0.01]

Stages (all acquisition costs are charged to --budget, simulated seconds):
  1. reset at the top, settle to z=0, 64×64 tunnelling-current prescan          (P7)
  2. per-site ln I(z) calibration at 64 sites, z = 0…1.2 Å                       (P10)
  3. top-down scan, 16 quadratic layers, settled layer changes, three short reads
     per site and transient inversion of the equilibrium Δf                     (P4/P5)
  4. re-read the 64 current sites → drift rate → drift-corrected heights        (P10)
  5. per-height Matérn GP with the height-aware "wide" prior                     (P6)
  6. Z PCHIP → Sader–Jarvis → potential U(x,y,z); Monte-Carlo 95 % band          (P11)
  7. apex / bulk separation, background sites from the current map               (P9)
Steps 1–7 use only the instrument's public readings. ``evaluate`` reads the dense
reference afterwards for scoring; it is never called by steps 1–7.
"""
import argparse
import json
import time
from copy import copy
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

import apex_bulk as ab
from active_eval import split, grid, invert, MEV, rms
from drift_study import scan as gauge_scan, corrected_rows, TOP
from dwell_sweep import design
from full_reference import build
from gp_xy import predict
from layered import layers, targets, test_columns
from noise_study import Noisy
from run_experiment import ROOT
from transient import Simulator, DATA

N_MC = 64


# ------------------------------------------------------------------ acquisition
def acquire(cache, native, budget, grid_yx, drift=0.0, noise=0.0, seed=0):
    heights = design(budget, 16, native)[0][2].copy()
    heights[-1] = TOP if drift > 0 else heights[-1]
    axes = (np.linspace(native[0][0], native[0][-1], grid_yx[0]),
            np.linspace(native[1][0], native[1][-1], grid_yx[1]), heights)
    with Simulator(DATA, drift_velocity_a_per_s=(0.0, 0.0, drift)) as sim:
        reader = copy(sim._reader)               # memory-mapped copy of the same official volume
        reader.h5 = {k: np.load(cache / (k + ".npy"), mmap_mode="r") for k in ("FrequencyShift", "Current")}
        sim._reader.point = reader.point
        instrument = Noisy(sim, noise, seed) if noise else sim
        data = gauge_scan(instrument, axes, budget)
        data["calls"] = sim.measurement_count
        reader.h5.clear()
    return data


# --------------------------------------------------------------- reconstruction
def reconstruct(rows, query, variant="wide", footprint=0.0, adaptive=False):
    """Per-height GP mean and latent SD at query (q,2). Returns heights, mean, sd (q, nz)."""
    planes = layers(rows)
    h = np.array([p[0] for p in planes])
    xy0 = planes[0][1]
    ml = footprint * h if footprint else None      # P18: length ≥ footprint × height
    shared = all(np.array_equal(p[1], xy0) for p in planes)
    if adaptive and shared:                        # P18b: only on degenerate layers
        from gp_xy import degenerate_floor
        ml = degenerate_floor(xy0, np.column_stack([p[2] for p in planes]), h, footprint or 1.0, variant)
    if shared:
        mean, sd, _ = predict(xy0, np.column_stack([p[2] for p in planes]), query, variant, ml)
        return h, mean, sd
    out = [predict(xy, v[:, None], query, variant, None if ml is None else ml[k:k + 1])
           for k, (_, xy, v) in enumerate(planes)]
    return h, np.column_stack([o[0][:, 0] for o in out]), np.column_stack([o[1][:, 0] for o in out])


def potential_with_band(h, mean, sd, native, params, n_mc=N_MC, seed=0):
    """U mean (from the GP mean) and pointwise MC standard deviation, meV."""
    z = native[2]
    u = invert(z * 1e-10, PchipInterpolator(h, mean, axis=1)(z), *params)[1] / MEV
    rng = np.random.default_rng(seed)
    acc = np.zeros_like(u)
    acc2 = np.zeros_like(u)
    for _ in range(n_mc):
        draw = mean + sd * rng.standard_normal(mean.shape)
        us = invert(z * 1e-10, PchipInterpolator(h, draw, axis=1)(z), *params)[1] / MEV
        acc += us
        acc2 += us * us
    var = np.maximum(acc2 / n_mc - (acc / n_mc) ** 2, 0)
    return u, np.sqrt(var)


def run(budget, grid_yx, drift, noise, seed=0, n_map=40):
    t0 = time.perf_counter()
    cache, native, params = build()
    y, x, z = native
    data = acquire(cache, native, budget, grid_yx, drift, noise, seed)
    t_acq = time.perf_counter() - t0
    rows = corrected_rows(data["rows"], data["v_hat"])
    ids = np.linspace(0, 199, n_map).round().astype(int)
    yy, xx = np.meshgrid(y[ids], x[ids], indexing="ij")
    qmap = np.column_stack([yy.ravel(), xx.ravel()])
    h, mean, sd = reconstruct(rows, qmap)
    u_map = invert(z * 1e-10, PchipInterpolator(h, mean, axis=1)(z), *params)[1].reshape(n_map, n_map, -1) / MEV
    logi = np.log(np.abs(RegularGridInterpolator((data["gy"], data["gx"]), data["current"])(qmap)) + 1e-6)
    apex, bulk, spread = ab.ensemble(u_map, yy, xx, logi.reshape(n_map, n_map))
    t_rec = time.perf_counter() - t0 - t_acq
    return dict(cache=cache, native=native, params=params, data=data, rows=rows, h=h,
                u_map=u_map, apex=apex, bulk=bulk, spread=spread, logi=logi.reshape(n_map, n_map),
                yy=yy, xx=xx, ids=ids, wall_acq_s=t_acq, wall_rec_s=t_rec)


# ------------------------------------------------------------------- evaluation
def evaluate(res):
    """Scores against both targets and calibrates the band (validation split → test split)."""
    cache, native, params = res["cache"], res["native"], res["params"]
    y, x, z = native
    ids = np.arange(2, 200, 5)
    val, _, test = split(ids)
    out = {}
    scale = curve_scale = 1.0
    for name, mask in (("validation", val), ("test", test)):
        ij = grid([ids, ids])[mask.ravel()]
        q = np.column_stack([y[ij[:, 0]], x[ij[:, 1]]])
        h, mean, sd = reconstruct(res["rows"], q)
        u, s = potential_with_band(h, mean, sd, native, params)
        u_ref, u_smooth = targets(cache, native, params, ij)
        err = u - u_smooth
        ratio = np.abs(err) / np.maximum(s, 1e-9)
        if name == "validation":                 # scalars fitted where we are allowed to look
            scale = float(np.quantile(ratio, 0.95) / 1.96)               # pointwise 95 %
            curve_scale = float(np.quantile(ratio.max(axis=1), 0.95) / 1.96)  # whole curve 95 %
        cover = lambda k: float(np.mean(np.abs(err) <= 1.96 * k * s))
        curve = lambda k: float(np.mean(np.all(np.abs(err) <= 1.96 * k * s, axis=1)))
        out[name] = dict(columns=len(ij), energy_meV=rms(u - u_ref), smooth_meV=rms(err),
                         smooth_near_meV=rms(err[:, z <= 5]), band_mean_meV=float((1.96 * s).mean()),
                         coverage_raw=cover(1.0), coverage_calibrated=cover(scale),
                         curve_coverage_pointwise_scale=curve(scale),
                         curve_band_mean_meV=float((1.96 * curve_scale * s).mean()),
                         curve_coverage_curve_scale=curve(curve_scale))
    # P19b: data-only band (no reference used in building it), checked on the test split.
    from confidence import robust_band
    ij = grid([ids, ids])[test.ravel()]
    q = np.column_stack([y[ij[:, 0]], x[ij[:, 1]]])
    u, hc, hp = robust_band(res["rows"], q, native, params)
    e = np.abs(u - targets(cache, native, params, ij)[1])
    out["robust_band_test"] = dict(curve_halfwidth_meV=float(hc.mean()), pointwise_coverage=float(np.mean(e <= hp)),
                                   curve_coverage=float(np.mean(np.all(e <= hc, axis=1))))
    out["band_scale_from_validation"] = scale
    out["curve_band_scale_from_validation"] = curve_scale
    return out


def figure(res, path):
    z = res["native"][2]
    ext = (res["xx"].min(), res["xx"].max(), res["yy"].max(), res["yy"].min())
    fig, ax = plt.subplots(2, 4, figsize=(16, 7.5), layout="constrained")
    for j, zz in enumerate((0.0, 1.0, 3.0, 8.0)):
        k = int(np.argmin(abs(z - zz)))
        im = ax[0, j].imshow(res["u_map"][..., k], extent=ext, cmap="viridis")
        ax[0, j].set_title(f"U(x,y), z={zz} Å (meV)")
        fig.colorbar(im, ax=ax[0, j], shrink=.8)
    im = ax[1, 0].imshow(res["logi"], extent=ext, cmap="magma")
    ax[1, 0].set_title("current prescan log|I|, z=0")
    fig.colorbar(im, ax=ax[1, 0], shrink=.8)
    a0 = res["apex"][..., 0]
    im = ax[1, 1].imshow(a0, extent=ext, cmap="RdBu_r", vmin=-abs(a0).max(), vmax=abs(a0).max())
    ax[1, 1].set_title("apex part, z=0 (meV)")
    fig.colorbar(im, ax=ax[1, 1], shrink=.8)
    ax[1, 2].plot(z, res["bulk"].mean((0, 1)), label="bulk (lateral mean)")
    ax[1, 2].plot(z, res["apex"].min((0, 1)), label="apex (min over XY)")
    ax[1, 2].set(xlabel="Z (Å)", ylabel="meV", title="components vs height")
    ax[1, 2].legend()
    rows = res["rows"]
    ax[1, 3].plot(rows[:, 5], rows[:, 2], ",")
    ax[1, 3].set(xlabel="simulated time (s)", ylabel="corrected Z (Å)", title="scan schedule")
    fig.savefig(path, dpi=120)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--budget", type=float, default=25.6)
    p.add_argument("--grid", type=int, nargs=2, default=(16, 32), metavar=("NY", "NX"))
    p.add_argument("--drift", type=float, default=0.0, help="Z drift in Å/s (≥ 0)")
    p.add_argument("--noise", type=float, default=0.0, help="Δf noise at 1 kHz bandwidth, Hz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--absolute", action="store_true",
                   help="also write U with the far-tail (P13) and SJ-bias (P17) corrections")
    a = p.parse_args()
    res = run(a.budget, a.grid, a.drift, a.noise, a.seed)
    out = ROOT / "results" / f"pipeline-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    d = res["data"]
    z = res["native"][2]
    every = slice(None, None, 10)
    np.savez_compressed(out / "fields.npz", z=z[every], y=res["yy"][:, 0], x=res["xx"][0],
                        U=res["u_map"][..., every], apex=res["apex"][..., every],
                        bulk=res["bulk"][..., every], apex_sd=res["spread"][..., every],
                        current=d["current"], rows=res["rows"])
    metrics = dict(config=vars(a), simulated_s=float(d["t_end"]), sites=len(d["rows"]),
                   layers=len(res["h"]), dwell_ms=1000 * float(d["dwell"]), calls=int(d["calls"]),
                   z_settling_waits_s=float(np.sum(d["waits"])), drift_estimate_A_per_s=float(d["v_hat"]),
                   wall_acquisition_s=res["wall_acq_s"], wall_reconstruction_s=res["wall_rec_s"],
                   apex_rms_z0_meV=rms(res["apex"][..., 0]), bulk_mean_z0_meV=float(res["bulk"][..., 0].mean()),
                   apex_decay_length_A=ab.decay_length(z, res["apex"])[0],
                   apex_background_sd_near_meV=rms(res["spread"][..., z <= 3]))
    if a.absolute:                               # optional: SJ with an exponential Δf tail past 30 Å
        from bulk_model import tail_invert
        nm = res["u_map"].shape[0]
        qmap = np.column_stack([res["yy"].ravel(), res["xx"].ravel()])
        h, mean, _ = reconstruct(res["rows"], qmap)
        df_map = PchipInterpolator(h, mean, axis=1)(z)
        u_abs, tail = tail_invert(z, df_map, res["params"], refine=5)   # P13 tail + P17 SJ-bias fix
        u_abs = u_abs.reshape(nm, nm, -1)
        np.savez_compressed(out / "fields_absolute.npz", z=z[every], U_tail_corrected=u_abs[..., every])
        metrics["tail_fit"] = dict(A_Hz=float(tail[0]), decay_length_A=float(tail[1]),
                                   mean_shift_z0_meV=float((u_abs[..., 0] - res["u_map"][..., 0]).mean()))
    if not a.no_eval:
        metrics["evaluation"] = evaluate(res)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    figure(res, out / "summary.png")
    print(json.dumps(metrics, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
