"""P14 evaluation: coverage of the self-calibrated band, no scale fitted on reference data."""
import csv

import numpy as np

import alloc_study as A
from active_eval import split, grid, rms
from confidence import loo_correlation, band
from drift_study import corrected_rows
from full_reference import build
from layered import targets
from pipeline import reconstruct
from run_experiment import ROOT

OUT = ROOT / "reports" / "selfcal"


def main():
    cache, native, params = build()
    y, x, z = native
    ids = np.arange(2, 200, 5)
    _, _, test = split(ids)
    ij = grid([ids, ids])[test.ravel()]
    q = np.column_stack([y[ij[:, 0]], x[ij[:, 1]]])
    u_ref, u_smooth = targets(cache, native, params, ij)
    results = []
    import glob
    from pathlib import Path
    # Scan files are keyed by a code hash; reuse whichever folder holds the P12 uniform runs.
    folder = Path(sorted(glob.glob(str(cache / "*" / "uniform-25.6-0.0-0.npz")))[0]).parent
    for path, kind, b, s, seed in A.jobs(cache):
        if kind != "uniform":
            continue
        path = folder / path.name
        with np.load(path) as d:
            rows = corrected_rows(d["rows"], float(d["v_hat"]))
        h, mean, sd = reconstruct(rows, q)
        R, loo_rms = loo_correlation(rows)
        zvec = loo_correlation.last_z
        variants = (("independent layers (P11 raw)", np.eye(len(h)), sd),
                    ("LOO correlation matrix (P14)", R, sd),
                    ("P14 + per-layer LOO rescale (P18)", R, sd * np.minimum(loo_rms, 1.0)))
        for label, RR, sdv in variants:
            u, sig, curve = band(h, mean, sdv, RR, native, params)
            err = u - u_smooth
            results.append(dict(seconds=b, noise_Hz=s, seed=seed, band=label,
                                smooth_meV=round(rms(err), 4),
                                pointwise_coverage=round(float(np.mean(np.abs(err) <= 1.96 * sig)), 4),
                                curve_multiplier=round(curve, 3),
                                curve_coverage=round(float(np.mean(np.all(np.abs(err) <= curve * sig, axis=1))), 4),
                                curve_halfwidth_meV=round(float((curve * sig).mean()), 4),
                                mean_adjacent_R=round(float(np.mean(np.diag(RR, 1))), 3)))
            print(results[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "selfcal_v2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
