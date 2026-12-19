"""WP3: decode bonds and write a version's answers from its fits -> prediction store.

    scripts/py scripts/run_decode.py --version v1 --jobs 20

Per movie: reads data/processed/fits/<version>/<set>/<movie_id>.json and _tracks.parquet
(scripts/run_fit.py), computes the posterior of k at every position (bondkin.fit.decode_movie:
averaged over each track's posterior of its mobility scale), answers the posterior mode, and
writes bonds to data/processed/predictions/<version>/bonds/, the posterior summary (mode, its
probability, posterior mean) to data/processed/posteriors/<version>/<set>/<movie_id>.parquet,
and params.csv. koff/kdig: the placeholder share of kloss (config/constants.toml [decision];
WP7 decides it). Deterministic (no random numbers).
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
from bondkin.constants import CONSTANTS_FILE, load_constants
from bondkin.fit import MovieFit, decode_movie
from bondkin.prep import prepare_movie
from bondkin.provenance import code_version, now_utc
from bondkin.submission import predictions_dir, save_movie_bonds, save_params

RATE_FLOOR_PER_S = 1e-4  # score.py's floor for rates: below it the log error saturates
FIT_FIELDS = set(MovieFit.__dataclass_fields__)


def fits_dir(version: str, set_name: str):
    return bondkin.PROCESSED_DIR / "fits" / version / set_name


def load_fit(version: str, set_name: str, movie_id: str) -> tuple[MovieFit, dict]:
    d = fits_dir(version, set_name)
    summary = json.loads((d / f"{movie_id}.json").read_text())
    tr = pd.read_parquet(d / f"{movie_id}_tracks.parquet")
    fit = MovieFit(**{k: v for k, v in summary.items() if k in FIT_FIELDS
                      and k not in ("x_hat", "x_sd")},
                   x_hat=tr["x_hat"].to_numpy(), x_sd=tr["x_sd"].to_numpy())
    return fit, summary


def run_movie(version: str, set_name: str, movie_id: str, consts: dict, n_nodes: int) -> dict:
    t0 = time.perf_counter()
    with threadpool_limits(1):
        st = prepare_movie(set_name, movie_id)
        fit, summary = load_fit(version, set_name, movie_id)
        k, p_mode, k_mean = decode_movie(st, fit, n_nodes=n_nodes)
    save_movie_bonds(version, set_name, movie_id, st.track_id, st.frame, k)
    post = bondkin.PROCESSED_DIR / "posteriors" / version / set_name
    post.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"track_id": st.track_id, "frame": st.frame, "k_mode": k.astype(np.int8),
                  "p_mode": p_mode.astype(np.float32), "k_mean": k_mean.astype(np.float32)}
                 ).to_parquet(post / f"{movie_id}.parquet", index=False)

    share = consts["decision"]["kdig_share_placeholder"]
    kon, kloss = fit.kon_per_s, fit.kloss_per_s
    floored = [n for n, val in (("kon", kon), ("kloss", kloss)) if val < RATE_FLOOR_PER_S]
    kon, kloss = max(kon, RATE_FLOOR_PER_S), max(kloss, RATE_FLOOR_PER_S)
    N = fit.n_sites
    occ = np.bincount(k, minlength=N + 1)[1:] / k.size
    return {
        "set": set_name, "movie_id": movie_id,
        "kon": kon, "koff": (1.0 - share) * kloss, "kdig": share * kloss,
        "D_anchor": fit.D_anchor_um2_s, "n_binders": N,
        "n_sites_source": summary["n_sites_source"], "particle": summary["particle"],
        "delta": fit.delta, "delta_source": summary["delta_source"],
        "kloss": kloss, "rate_floor_applied": ",".join(floored),
        "se_log_kon": fit.se_log_kon, "se_log_kloss": fit.se_log_kloss,
        "se_log_D_anchor": fit.se_log_D_anchor, "se_delta": fit.se_delta, "loglik": fit.loglik,
        "converged": fit.converged, "rounds": len(fit.rounds), "n_forward": fit.n_forward,
        "kon_init": fit.init["kon_per_s"], "kloss_init": fit.init["kloss_per_s"],
        "D_anchor_init": fit.init["D_anchor_um2_s"],
        "sigma2_um2": fit.sigma2_um2, "p_gap": fit.p_gap, "dt_s": st.dt_s,
        "n_positions": st.n_positions, "n_tracks": st.n_tracks,
        "share_censored": float(st.censored.mean()), "x_hat_sd": float(np.std(fit.x_hat)),
        "mean_k": float(k.mean()), "share_k1": float(occ[0]), "share_kN": float(occ[-1]),
        "mean_p_mode": float(p_mode.mean()),
        "fit_seconds": summary["wall_seconds"], "decode_seconds": time.perf_counter() - t0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="v1")
    ap.add_argument("--sets", nargs="+", default=list(bondkin.SETS), choices=bondkin.SETS)
    ap.add_argument("--movies", nargs="*", help="restrict to these movie ids")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--nodes", type=int, default=5, help="Gauss-Hermite nodes over log s")
    args = ap.parse_args(argv)

    consts = load_constants()
    jobs = [(s, m) for s in args.sets for m in bondkin.load_movies(s)["movie_id"]
            if not args.movies or m in args.movies]
    missing = [(s, m) for s, m in jobs if not (fits_dir(args.version, s) / f"{m}.json").exists()]
    if missing:
        print(f"no fit for {len(missing)} movies, e.g. {missing[:3]}; run scripts/run_fit.py")
        return 1
    print(f"{now_utc()} decode {args.version}: {len(jobs)} movies, {args.jobs} workers", flush=True)
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=args.jobs, verbose=0)(
        delayed(run_movie)(args.version, s, m, consts, args.nodes) for s, m in jobs)
    params = pd.DataFrame(rows)
    if set(args.sets) == set(bondkin.SETS) and not args.movies:
        save_params(args.version, params)
        manifest = {
            "version": args.version,
            "method": "HMM (WP3): exact CTMC transitions, per-track mobility scale, ML rates"
                      + ("; delta free per movie (G1)" if params["delta_source"].eq("free").all()
                         else "; delta by particle type")
                      + "; posterior-mode bonds; koff/kdig placeholder share",
            "created_utc": now_utc(), "code": code_version(),
            "command": "scripts/py scripts/run_decode.py " + " ".join(argv or sys.argv[1:]),
            "constants_file": str(CONSTANTS_FILE.relative_to(bondkin.REPO_ROOT)),
            "constants": consts, "movies": len(params),
            "positions": int(params["n_positions"].sum()),
            "wall_seconds_decode": round(time.perf_counter() - t0, 1),
            "fit_seconds_sum": round(float(params["fit_seconds"].sum()), 1),
            "flags": {
                "n_sites_provisional_movies": int((params["n_sites_source"] != "condition").sum()),
                "not_converged_movies": int((~params["converged"]).sum()),
                "rate_floor_movies": int((params["rate_floor_applied"] != "").sum()),
                "kdig": "placeholder share of kloss, not an estimate",
            },
        }
        (predictions_dir(args.version) / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str) + "\n")
        print("flags", manifest["flags"])
    else:
        print("partial run: params.csv and manifest not written")
    print(f"done in {time.perf_counter() - t0:.0f} s")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(params[["set", "movie_id", "kon", "kloss", "D_anchor", "mean_k", "mean_p_mode",
                      "converged", "fit_seconds"]].round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
