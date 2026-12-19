"""Attempts to break the fit, on columns that we simulate ourselves with known values (the kit's NominalModel).

    python stress.py edge0 edge1 objective+0.2 objective+0.02

edgeN: every hidden parameter at +/-2.5 prior sigma, random signs.
objective+P: the objective lens, which the fit takes as exactly nominal, is P per cent stronger.
"""
import json
import os
import sys

import numpy as np

from colfit import CHI2_OK, ParallelModel, fit_multistart
from run import load_design, measure


def main(trials):
    from mlm3.column_oracle.identifiability import NominalModel
    design = load_design("chosen60")
    pm = ParallelModel(4)
    os.makedirs("results", exist_ok=True)
    for trial in trials:
        sim = NominalModel("L1")
        if trial.startswith("edge"):
            rng = np.random.default_rng(1000 + int(trial[4:]))
            xt = pm.x0 + 2.5 * pm.prior * rng.choice([-1.0, 1.0], len(pm.x0))
        else:
            rng = np.random.default_rng(1001)      # the same hidden column for every size of the mismatch
            xt = pm.x0 + pm.prior * np.clip(rng.normal(size=len(pm.x0)), -2.5, 2.5)
            sim.B_nominal["objective_lens"] *= 1 + float(trial.split("+")[1]) / 100
        sim.set_params(dict(zip(pm.keys, xt)))
        y, ok, nray = measure(sim, design)
        np.savez("results/stress_%s.npz" % trial, y=y, ok=ok, nray=nray)
        (x, cov, chi2, _, _), starts = fit_multistart(pm, design, y, ok, nray, 3, verbose=False)
        sd, e = np.sqrt(np.diag(cov)), (x - xt) / pm.prior
        row = dict(trial=trial, usable=int(ok.sum()), chi2=float(chi2), rejected=bool(chi2 > CHI2_OK),
                   max_err_over_prior=float(np.abs(e).max()), median_err_over_prior=float(np.median(np.abs(e))),
                   inside_2sigma=int((np.abs(x - xt) <= 2 * sd).sum()), starts=starts)
        json.dump(row, open("results/stress_%s.json" % trial, "w"), indent=1)
        print("%s: %d of 60 images usable, chi2/dof %.2f%s, |error| median %.4f, max %.4f prior sigma, %d of 18 inside 2 sigma"
              % (trial, row["usable"], chi2, " REJECTED" if row["rejected"] else "", row["median_err_over_prior"],
                 row["max_err_over_prior"], row["inside_2sigma"]), flush=True)
    pm.close()


if __name__ == "__main__":
    main(sys.argv[1:] or ["edge0", "edge1", "edge2", "objective+0.2", "objective+0.05", "objective+0.02"])
