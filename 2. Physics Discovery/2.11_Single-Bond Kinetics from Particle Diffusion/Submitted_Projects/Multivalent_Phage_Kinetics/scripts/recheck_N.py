"""Re-check N (6 vs 18) for movies whose quick selection was a near tie.

    python scripts/recheck_N.py validate      # data movies with known N that are near ties (measures accuracy)
    python scripts/recheck_N.py test          # near-tie test movies; writes results/fits/N_recheck.csv

The quick selection in fit_all_movies.py compares N = 6 and N = 18 on a 40k-row subsample after 15 EM steps.
Here both models are fitted on a larger subsample (80k rows, 30 E-steps),
heterogeneous mobility included, and the larger log-likelihood wins (same number of free parameters).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import baselines as bl
from phagekin.config import RESULTS
from phagekin.hmm import CTParams, MovieData, fit_ct
from phagekin.io import load_movies, load_tracks

FITS = RESULTS / "fits"
GRID = np.linspace(0.7, 1.3, 5)
TIE = 1.5e-4          # |ll18 - ll6| / 40000 rows below this = near tie (all 3 data errors fall inside)
mode = sys.argv[1] if len(sys.argv) > 1 else "validate"
part, nparts = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
out_fn = FITS / f"N_recheck_{mode}_{part}.csv"
done = pd.read_csv(out_fn) if out_fn.exists() else pd.DataFrame(columns=["movie_id"])

cands = []
for f in sorted(FITS.glob("*.json")):
    j = json.load(open(f))
    if j.get("Nsel_method") != "LL":
        continue
    if mode == "validate" and j["split"] != "data":
        continue
    if mode == "test" and j["split"] != "test":
        continue
    d = abs(j["Nsel_ll18"] - j["Nsel_ll6"]) / 40000
    if d < TIE:
        cands.append(j)
cands = cands[part::nparts]
print(f"{len(cands)} near-tie movies ({mode}, part {part}/{nparts})", flush=True)

meta = pd.concat([load_movies(s).assign(split=s) for s in ("data", "test")]).set_index("movie_id")
rows = done.to_dict("records")
for j in cands:
    m = j["movie_id"]
    if (done["movie_id"] == m).any():
        continue
    mv = meta.loc[m]
    md = MovieData(load_tracks(mv["split"], m), float(mv["dt_s"]), int(mv["n_frames"]), 12)
    rng = np.random.default_rng(7)
    order = rng.permutation(len(md.lengths))
    sub = md.subset(order[:np.searchsorted(np.cumsum(md.lengths[order]), 80_000) + 1])
    ll = {}
    for N in (6, 18):
        _, A0 = bl.ladder(sub, N, 0.239, 0.947)
        p0 = CTParams(N=N, dt=sub.dt, A=A0, delta=0.239, sig2=1e-3, u=np.array([0.01 if N == 6 else 0.004]), kloss=0.01,
                      s_grid=GRID, s_prior=np.full(5, 0.2))
        _, h = fit_ct(sub, p0, n_iter=30, tol=1e-8, fix_delta=True, budget=2_000_000)
        ll[N] = max(x["ll"] for x in h)
    N_new = 18 if ll[18] > ll[6] else 6
    r = dict(movie_id=m, split=j["split"], N_known=j.get("N_known"), N_quick=j["N"] if j["split"] == "test" else j["N_selected"],
             N_recheck=N_new, ll6=ll[6], ll18=ll[18], dll_per_row=(ll[18] - ll[6]) / len(sub.df), rows=len(sub.df))
    rows.append(r); pd.DataFrame(rows).to_csv(out_fn, index=False)
    print(r, flush=True)
res = pd.DataFrame(rows)
if mode == "validate" and len(res):
    res["quick_ok"] = res["N_quick"] == res["N_known"]; res["recheck_ok"] = res["N_recheck"] == res["N_known"]
    print(res[["movie_id", "N_known", "N_quick", "N_recheck", "dll_per_row"]].to_string(index=False))
    print("quick accuracy", res["quick_ok"].mean(), " recheck accuracy", res["recheck_ok"].mean())
