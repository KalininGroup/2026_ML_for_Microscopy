"""Challenge 2.4, level L1: acquire the settings on a practice column, fit, score with the kit's scorer.

    python run.py --seeds 201 202 203 --design chosen60

Designs: chosen60 (design.json), random60 (same pool, random choice: design_random.json), default37 (the organisers').
The column is used through its public calls only; truth() is read after the fit, to score it.
"""
import argparse
import json
import os
import time

import numpy as np

from colfit import CHI2_OK, ParallelModel, acquire, fit_multistart

HERE = os.path.dirname(os.path.abspath(__file__))


def load_design(name):
    if name == "default37":
        from mlm3.column_oracle.identifiability import default_design
        return default_design("L1", rich=True)
    return json.load(open(os.path.join(HERE, {"chosen60": "design.json", "random60": "design_random.json"}[name])))["design"][:60]


def measure(col, design):
    """Features, usable flag and number of simulated rays of one image per setting."""
    y, ok, nray = [], [], []
    for i, s in enumerate(design):
        f, o, n = acquire(col, s)
        y.append(f); ok.append(o); nray.append(n)
        if i % 10 == 0:
            print("   image %d of %d" % (i + 1, len(design)), flush=True)
    return np.array(y), np.array(ok), np.array(nray)


def submission(pm, x, cov, seed, n_acq, team="ucm"):
    """The kit's submission: value and 1 sigma of each parameter, verdict from sigma / prior sigma."""
    est, ident = {}, {}
    for (el, k), v, s, p in zip(pm.keys, x, np.sqrt(np.diag(cov)), pm.prior):
        est.setdefault(el, {})[k] = [float(v), float(s)]
        ident["%s.%s" % (el, k)] = "well" if s / p < 0.1 else "coarse" if s / p < 0.5 else "not"
    return dict(team=team, level="L1", seed=int(seed), acquisitions=int(n_acq), estimates=est, identifiability=ident)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--design", default="chosen60", choices=["chosen60", "random60", "default37"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    from mlm3.column_oracle import ColumnOracle
    from mlm3.column_oracle.score import score
    os.makedirs(a.out, exist_ok=True)
    design = load_design(a.design)
    pm = ParallelModel(a.procs)
    for seed in a.seeds:
        t0 = time.time()
        col = ColumnOracle("L1", seed)
        cache = "%s/features_%s_seed%d.npz" % (a.out, a.design, seed)
        if os.path.exists(cache):
            z = np.load(cache); y, ok, nray = z["y"], z["ok"], z["nray"]
        else:
            y, ok, nray = measure(col, design)
            np.savez(cache, y=y, ok=ok, nray=nray)
        (x, cov, chi2, _, _), starts = fit_multistart(pm, design, y, ok, nray, 3, verbose=False)
        rejected = bool(chi2 > CHI2_OK)           # the fit does not explain the images: submit the drawing
        if rejected:
            x, cov = pm.x0, np.diag(pm.prior ** 2)
        # ---- scoring only below this line
        truth = col.truth()
        xt = np.array([truth[el][k] for el, k in pm.keys])
        sc = score(submission(pm, x, cov, seed, len(y)), truth, col.public_nominal)
        drawing = score(submission(pm, pm.x0, np.diag(pm.prior ** 2), seed, 0), truth, col.public_nominal)
        sd = np.sqrt(np.diag(cov))
        res = dict(seed=seed, design=a.design, total=sc["total"], accuracy=sc["accuracy"], interval=sc["interval"],
                   drawing_total=drawing["total"], drawing_err_over_prior=((pm.x0 - xt) / pm.prior).tolist(),
                   chi2=float(chi2), rejected=rejected, usable=int(ok.sum()), images=len(y),
                   err_over_prior=((x - xt) / pm.prior).tolist(), sigma_over_prior=(sd / pm.prior).tolist(),
                   z=((x - xt) / sd).tolist(), starts=starts, keys=["%s.%s" % k for k in pm.keys])
        json.dump(res, open("%s/score_%s_seed%d.json" % (a.out, a.design, seed), "w"), indent=1)
        print("%s seed %d: score %.4f (drawing %.4f), chi2/dof %.2f%s, %d of %d images usable, %d of 18 inside 2 sigma, "
              "%.0f s" % (a.design, seed, sc["total"], drawing["total"], chi2, " REJECTED" if rejected else "", ok.sum(),
                          len(y), (np.abs(x - xt) <= 2 * sd).sum(), time.time() - t0), flush=True)
    pm.close()


if __name__ == "__main__":
    main()
