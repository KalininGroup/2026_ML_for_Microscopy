"""WP3: fit the bond HMM to every movie (bondkin.fit) -> data/processed/fits/<version>/<set>/.

    scripts/py scripts/run_fit.py --version v1 --jobs 20
    scripts/py scripts/run_fit.py --version v1 --sets examples_bonds examples_kinetics

Per movie: steps (bondkin.prep), σ² and p_gap (bondkin.nuisance), initial guess from the WP1
baseline path and the first-step model, then the fit of bondkin.fit (model in its docstring).
N and δ: the condition's N and the δ of its particle type (config/constants.toml [ladder]);
test movies get N = 6 and the pooled δ until WP6 (flagged). With --free-delta (v2 on, gate G1
of WP4) δ is fitted per movie, starting from that value. Writes <movie_id>.json (summary)
and <movie_id>_tracks.parquet (per-track scale x̂ = log ŝ and its sd). Resumable: movies with a
summary are skipped unless --force. Deterministic (no random numbers).
"""

from __future__ import annotations

import argparse
import json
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

PROVISIONAL_N = 6


def fits_dir(version: str, set_name: str):
    return bondkin.PROCESSED_DIR / "fits" / version / set_name


def model_choice(st, consts: dict, conditions: pd.DataFrame) -> dict:
    """N and δ for one movie, with where they come from."""
    lad = consts["ladder"]
    if st.condition_id is not None:
        particle = str(conditions.loc[st.condition_id, "particle"])
        return {"n_sites": int(st.n_sites), "n_sites_source": "condition", "particle": particle,
                "delta": float(lad["delta_by_particle"][particle]), "delta_source": "particle"}
    return {"n_sites": PROVISIONAL_N, "n_sites_source": f"provisional_{PROVISIONAL_N}",
            "particle": "unknown", "delta": float(lad["delta"]), "delta_source": "pooled"}


def run_movie(version: str, set_name: str, movie_id: str, consts: dict, conditions: pd.DataFrame,
              force: bool, free_delta: bool = False) -> dict:
    out = fits_dir(version, set_name)
    js = out / f"{movie_id}.json"
    if js.exists() and not force:
        return {"set": set_name, "movie_id": movie_id, "status": "skipped"}
    with threadpool_limits(1):
        t0 = time.perf_counter()
        st = prepare_movie(set_name, movie_id)
        nu = estimate_nuisance(st)
        mc = model_choice(st, consts, conditions)
        init = initial_guess(st, mc["n_sites"], mc["delta"], nu.sigma2_um2, nu.p_gap,
                             nu.D_first_um2_s, consts["baseline"]["half_window_frames"],
                             consts["first_step"]["ratio_to_D_anchor"])
        fit = fit_movie(st, mc["n_sites"], mc["delta"], nu.sigma2_um2, nu.p_gap,
                        consts["scale"]["tau_D"], init, free_delta=free_delta)
        if free_delta:
            mc = {**mc, "delta_start": mc["delta"], "delta": fit.delta, "delta_source": "free"}
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"track_id": st.track_ids, "x_hat": fit.x_hat, "x_sd": fit.x_sd}).to_parquet(
        out / f"{movie_id}_tracks.parquet", index=False)
    summary = {**fit.summary(), **mc, "nuisance": nu.as_dict(), "code": code_version(), "created_utc": now_utc(),
               "wall_seconds": time.perf_counter() - t0}
    js.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return {"set": set_name, "movie_id": movie_id, "status": "fitted",
            "seconds": round(summary["wall_seconds"], 1), "converged": fit.converged,
            "n_positions": st.n_positions}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="v1")
    ap.add_argument("--sets", nargs="+", default=list(bondkin.SETS), choices=bondkin.SETS)
    ap.add_argument("--movies", nargs="*", help="restrict to these movie ids")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--free-delta", action="store_true", help="fit δ per movie (G1, WP4)")
    args = ap.parse_args(argv)

    consts = load_constants()
    conditions = bondkin.load_conditions()
    jobs = []
    for s in args.sets:
        mv = bondkin.load_movies(s, with_conditions=False)
        for _, r in mv.iterrows():
            if not args.movies or r.movie_id in args.movies:
                jobs.append((s, r.movie_id, float(r.n_frames) * float(r.n_tracks)))
    jobs.sort(key=lambda j: -j[2])  # largest movies first, for load balance
    print(f"{now_utc()} fit {args.version}: {len(jobs)} movies, {args.jobs} workers, "
          f"code {code_version()}", flush=True)
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_movie)(args.version, s, m, consts, conditions, args.force, args.free_delta)
        for s, m, _ in jobs)
    df = pd.DataFrame(rows)
    print(f"done in {time.perf_counter() - t0:.0f} s")
    print(df.groupby(["set", "status"]).size().to_string())
    if "seconds" in df:
        print(df.dropna(subset=["seconds"]).sort_values("seconds").tail(8).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
