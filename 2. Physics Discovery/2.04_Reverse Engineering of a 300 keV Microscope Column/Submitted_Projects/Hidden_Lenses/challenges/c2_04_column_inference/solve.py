"""Challenge 2.4: reconstruct the hidden column behind a column-oracle server and write the submission JSON.

    python -m mlm3.column_oracle.server --level L1 --seed 3 --budget 3000 --time-limit 5400 &       # port 8790
    python solve.py --level L1 --seed 3 --url http://127.0.0.1:8790 --out submission_L1_3.json --team ucm

Only the public calls of the server are used (reset, set_specimen, set_lens, set_deflector, acquire).
Level L1 is solved. For L2 and L3 the method is not built: the file then holds the nominal design with the
prior sigma and a note, so that it is a valid submission and not a claim. At every level that file is written
first and replaced at the end, so a run that is cut short still leaves a valid submission.
"""
import argparse
import json
import os
import time

os.environ.setdefault("NUMBA_NUM_THREADS", "1")      # the fit runs in --procs processes: one thread in each is enough
from urllib.parse import urlparse

import numpy as np

import colfit
from colfit import ParallelModel, fit_multistart
from run import measure, submission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L1")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8790")
    ap.add_argument("--out", required=True)
    ap.add_argument("--team", default="ucm")
    ap.add_argument("--n", type=int, default=60, help="number of acquisitions (first n of design.json)")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    level = a.level.upper()
    t0 = time.time()
    from mlm3.column_oracle.client import ColumnClient
    u = urlparse(a.url if "//" in a.url else "http://" + a.url)
    col = ColumnClient(host=u.hostname or "127.0.0.1", port=u.port or 8790, timeout=600.0)
    from mlm3.column_oracle.score import prior_sigma
    nom, hid = col.nominal(), col.hidden_parameters()
    est = {el: {k: [0.0 if k == "hysteresis" else float(nom[el].get(k, 1.0 if k == "gain" else 0.0)),
                    float(prior_sigma(k, nom[el]))] for k in ks} for el, ks in hid.items()}
    sub = dict(team=a.team, level=level, seed=a.seed, acquisitions=0, estimates=est,
               identifiability={"%s.%s" % (el, k): "not" for el, ks in hid.items() for k in ks},
               note="no measurement used: nominal design and prior sigma; the identifiability entries are "
                    "placeholders, not a claim")
    json.dump(sub, open(a.out, "w"), indent=1)
    if level != "L1":
        print("level %s is not solved by this program: nominal design written to %s" % (level, a.out))
        return
    design = json.load(open(colfit.os.path.join(colfit.os.path.dirname(colfit.os.path.abspath(__file__)),
                                                "design.json")))["design"][:a.n]
    pm = ParallelModel(a.procs)
    y, ok, nray = measure(col, design)
    used = col.state().get("budget_used", len(y))      # in full acquisitions: an image at binning 4 costs 1/2
    print("%d acquisitions, %d usable, %.0f s" % (len(y), ok.sum(), time.time() - t0), flush=True)
    (x, cov, chi2, r, cost), table = fit_multistart(pm, design, y, ok, nray, 3, verbose=False)
    for row in table:
        print("start %(start)d: cost %(cost).5g, chi2/dof %(chi2).3g, largest difference from the best solution "
              "%(max_diff_from_best_in_prior_sigma).4f prior sigma" % row, flush=True)
    if chi2 > colfit.CHI2_OK:
        print("fit rejected (chi2/dof %.3g): the nominal design with the prior sigma is written" % chi2)
        x, cov = pm.x0, np.diag(pm.prior ** 2)
    sub = submission(pm, x, cov, a.seed, len(y), a.team)
    sub.update(acquisitions=used, images=len(y))
    sub["fit"] = dict(chi2_per_dof=float(chi2), usable_acquisitions=int(ok.sum()), starts=table)
    json.dump(sub, open(a.out, "w"), indent=1)
    pm.close()
    print("written %s in %.0f s" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
