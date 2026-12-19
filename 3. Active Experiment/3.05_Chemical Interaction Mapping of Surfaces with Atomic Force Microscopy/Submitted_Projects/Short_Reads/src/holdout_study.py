"""P19: add a data-only Z-interpolation term to the P14 band; held-out columns were tried first."""
import csv
import glob
from pathlib import Path

import numpy as np

import alloc_study as A
from active_eval import split, grid, rms
from confidence import loo_correlation, band, z_interp_floor
from drift_study import corrected_rows
from full_reference import build
from layered import targets
from pipeline import reconstruct
from run_experiment import ROOT

OUT = ROOT / "reports" / "holdout"


def main():
    cache, native, params = build()
    y, x, z = native
    ids = np.arange(2, 200, 5)
    ij = grid([ids, ids])[split(ids)[2].ravel()]
    q = np.column_stack([y[ij[:, 0]], x[ij[:, 1]]])
    _, u_smooth = targets(cache, native, params, ij)
    folder = Path(sorted(glob.glob(str(cache / "*" / "uniform-25.6-0.0-0.npz")))[0]).parent
    results = []
    for path, kind, b, s, seed in A.jobs(cache):
        if kind != "uniform":
            continue
        with np.load(folder / path.name) as d:
            rows = corrected_rows(d["rows"], float(d["v_hat"]))
        h, mean, sd = reconstruct(rows, q)
        u, sig, mc_curve = band(h, mean, sd, loo_correlation(rows)[0], native, params)
        err = np.abs(u - u_smooth)
        zf = z_interp_floor(h, mean, native, params)
        from layered import layers
        hs = np.array([p[0] for p in layers(rows)])
        h2, mean2, sd2 = reconstruct(rows, q, footprint=1.0)
        u2, sig2, k2 = band(h2, mean2, sd2, loo_correlation(rows, min_length=hs)[0], native, params)
        err2 = np.abs(u2 - u_smooth)
        zf2 = z_interp_floor(h2, mean2, native, params)
        for label, add, u, sig, mc_curve, err in (
                ("P14", None, u, sig, mc_curve, err),
                ("P19 = P14 + Z-interpolation term", zf, u, sig, mc_curve, err),
                ("P19b = P19 with length >= z", zf2, u2, sig2, k2, err2)):
            hw_c = mc_curve * sig if add is None else np.sqrt((mc_curve * sig) ** 2 + add ** 2)
            hw_p = 1.96 * sig if add is None else np.sqrt((1.96 * sig) ** 2 + add ** 2)
            results.append(dict(seconds=b, noise_Hz=s, seed=seed, band=label, smooth_meV=round(rms(u - u_smooth), 4),
                                pointwise_coverage=round(float(np.mean(err <= hw_p)), 4),
                                curve_coverage=round(float(np.mean(np.all(err <= hw_c, axis=1))), 4),
                                curve_coverage_z_le_15=round(float(np.mean(np.all((err <= hw_c)[:, z <= 15], axis=1))), 4),
                                curve_halfwidth_meV=round(float(hw_c.mean()), 4),
                                halfwidth_over_rmse=round(float(hw_c.mean() / rms(u - u_smooth)), 2)))
            print(results[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "holdout.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
