"""WP3 item 7 (plan WP2): fit δ freely per movie inside the HMM, as an unsupervised check of the
ladder where no truth exists (N = 18 movies; P22 against 9NA).

    scripts/py scripts/check_delta.py --conditions C01 C03 C06 C02 C14 C09 C04 --jobs 20

Same model and fit as scripts/run_fit.py (bondkin.fit), with δ as a fourth free parameter,
started at the particle type's δ of WP2. Writes results/tables/delta_free.csv and prints a
summary per condition. Deterministic (no random numbers).
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import bondkin
from bondkin.constants import load_constants
from bondkin.fit import fit_movie, initial_guess
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import prepare_movie
from bondkin.provenance import code_version, now_utc


def run_movie(set_name: str, movie_id: str, consts: dict, particle: str) -> dict:
    with threadpool_limits(1):
        st = prepare_movie(set_name, movie_id)
        nu = estimate_nuisance(st)
        d0 = float(consts["ladder"]["delta_by_particle"][particle])
        init = initial_guess(st, st.n_sites, d0, nu.sigma2_um2, nu.p_gap, nu.D_first_um2_s,
                             consts["baseline"]["half_window_frames"],
                             consts["first_step"]["ratio_to_D_anchor"])
        f = fit_movie(st, st.n_sites, d0, nu.sigma2_um2, nu.p_gap, consts["scale"]["tau_D"],
                      init, free_delta=True)
    return {"set": set_name, "movie_id": movie_id, "condition_id": st.condition_id,
            "particle": particle, "n_sites": st.n_sites, "delta_type": d0, "delta": f.delta,
            "se_delta": f.se_delta, "kon": f.kon_per_s, "kloss": f.kloss_per_s,
            "D_anchor": f.D_anchor_um2_s, "loglik": f.loglik, "converged": f.converged,
            "seconds": f.seconds}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=20)
    args = ap.parse_args(argv)
    consts = load_constants()
    cond = bondkin.load_conditions()
    jobs = []
    for s in ("data", "examples_bonds", "examples_kinetics"):
        mv = bondkin.load_movies(s)
        mv = mv[mv.condition_id.isin(args.conditions)]
        jobs += [(s, r.movie_id, cond.loc[r.condition_id, "particle"]) for _, r in mv.iterrows()]
    print(f"{now_utc()} free-δ fits: {len(jobs)} movies, code {code_version()}", flush=True)
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=args.jobs)(delayed(run_movie)(s, m, consts, p) for s, m, p in jobs)
    df = pd.DataFrame(rows)
    out = bondkin.REPO_ROOT / "results" / "tables" / "delta_free.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.6g")
    df["w"] = 1 / df.se_delta**2
    g = df.groupby(["condition_id", "particle", "n_sites"]).apply(lambda x: pd.Series({
        "movies": len(x), "delta_median": x.delta.median(),
        "delta_ivw": float((x.w * x.delta).sum() / x.w.sum()),
        "se_ivw": float(1 / np.sqrt(x.w.sum())), "delta_sd_between": x.delta.std(),
        "delta_type": x.delta_type.iloc[0]}), include_groups=False)
    print(g.round(4).to_string())
    print(f"wrote {out.relative_to(bondkin.REPO_ROOT)} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
