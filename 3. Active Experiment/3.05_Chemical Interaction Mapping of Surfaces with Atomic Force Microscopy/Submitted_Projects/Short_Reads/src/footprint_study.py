"""P18: physical footprint prior — GP length on layer z must be ≥ c·z. Data-only band (P14)."""
import csv
import glob
from pathlib import Path

import numpy as np

import alloc_study as A
from active_eval import split, grid, rms
from confidence import loo_correlation, band
from drift_study import corrected_rows
from full_reference import build
from layered import targets, layers
from gp_xy import degenerate_floor
from pipeline import reconstruct
from run_experiment import ROOT

OUT = ROOT / "reports" / "footprint"


def main():
    cache, native, params = build()
    y, x, z = native
    ids = np.arange(2, 200, 5)
    ij = grid([ids, ids])[split(ids)[2].ravel()]
    q = np.column_stack([y[ij[:, 0]], x[ij[:, 1]]])
    u_ref, u_smooth = targets(cache, native, params, ij)
    folder = Path(sorted(glob.glob(str(cache / "*" / "uniform-25.6-0.0-0.npz")))[0]).parent
    results = []
    for path, kind, b, s, seed in A.jobs(cache):
        if kind != "uniform":
            continue
        with np.load(folder / path.name) as d:
            rows = corrected_rows(d["rows"], float(d["v_hat"]))
        hs = np.array([p[0] for p in layers(rows)])
        pl = layers(rows)
        floor = degenerate_floor(pl[0][1], np.column_stack([p[2] for p in pl]), hs)
        for c in (0.0, 1.0, "adaptive"):
            if c == "adaptive":
                h, mean, sd = reconstruct(rows, q, adaptive=True)
                R, _ = loo_correlation(rows, min_length=floor)
            else:
                h, mean, sd = reconstruct(rows, q, footprint=c)
                R, _ = loo_correlation(rows, min_length=c * hs if c else None)
            u, sig, curve = band(h, mean, sd, R, native, params)
            err = u - u_smooth
            results.append(dict(seconds=b, noise_Hz=s, seed=seed, footprint_c=c,
                                degenerate_layers=int(np.count_nonzero(floor)),
                                smooth_meV=round(rms(err), 4), energy_meV=round(rms(u - u_ref), 4),
                                pointwise_coverage=round(float(np.mean(np.abs(err) <= 1.96 * sig)), 4),
                                curve_coverage=round(float(np.mean(np.all(np.abs(err) <= curve * sig, axis=1))), 4),
                                curve_halfwidth_meV=round(float((curve * sig).mean()), 4)))
            print(results[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "footprint_adaptive.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
