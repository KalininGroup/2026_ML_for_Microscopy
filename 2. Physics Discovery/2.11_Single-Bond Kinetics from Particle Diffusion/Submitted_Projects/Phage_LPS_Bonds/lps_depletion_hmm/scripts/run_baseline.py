"""WP1 baseline over all movies -> prediction store ``data/processed/predictions/<version>/``.

    scripts/py scripts/run_baseline.py --version v0 --jobs 12

Per movie: step arrays (bondkin.prep), nuisance (bondkin.nuisance), bonds by windowed D snapped
to the ladder and rates by flux balance (bondkin.baseline; model and biases in its docstring).
N is the condition's N where known; test movies get N = 6, flagged ``n_sites_source =
provisional_6`` (WP6 infers N). kdig is a placeholder share of kloss (config/constants.toml).
Deterministic (no random numbers).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import bondkin
from bondkin.baseline import baseline_bonds, balance_rates, count_rates
from bondkin.constants import CONSTANTS_FILE, load_constants
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import prepare_movie
from bondkin.provenance import code_version, now_utc
from bondkin.submission import predictions_dir, save_movie_bonds, save_params

PROVISIONAL_N = 6
RATE_FLOOR_PER_S = 1e-4  # score.py's floor for rates: below it the log error saturates


def run_movie(version: str, set_name: str, movie_id: str, consts: dict) -> dict:
    t0 = time.perf_counter()
    st = prepare_movie(set_name, movie_id)
    nu = estimate_nuisance(st)
    if st.n_sites is not None:
        N, n_source = st.n_sites, "condition"
    else:
        N, n_source = PROVISIONAL_N, f"provisional_{PROVISIONAL_N}"
    delta = consts["ladder"]["delta"]
    ratio = consts["first_step"]["ratio_to_D_anchor"]
    H = consts["baseline"]["half_window_frames"]
    share = consts["decision"]["kdig_share_placeholder"]

    D_anchor = nu.D_first_um2_s / ratio
    k, D_hat = baseline_bonds(st, N, nu.sigma2_um2, D_anchor, delta, H)
    bal = balance_rates(st, k, N)
    cnt = count_rates(st, k, N)
    kon, kloss = bal.kon_per_s, bal.kloss_per_s
    floored = []
    if not np.isfinite(kon) or kon < RATE_FLOOR_PER_S:
        kon = RATE_FLOOR_PER_S
        floored.append("kon")
    if not np.isfinite(kloss) or kloss < RATE_FLOOR_PER_S:
        kloss = RATE_FLOOR_PER_S
        floored.append("kloss")
    save_movie_bonds(version, set_name, movie_id, st.track_id, st.frame, k)

    occ = np.bincount(k, minlength=N + 1)[1:] / k.size
    return {
        "set": set_name, "movie_id": movie_id,
        "kon": kon, "koff": (1.0 - share) * kloss, "kdig": share * kloss, "D_anchor": D_anchor,
        "n_binders": N, "n_sites_source": n_source,
        "kloss": kloss, "rate_floor_applied": ",".join(floored),
        "kon_count": cnt.kon_per_s, "kloss_count": cnt.kloss_per_s,
        "share_changing_steps": cnt.share_changing_steps,
        "n_detach": bal.n_detach,
        "sigma2_um2": nu.sigma2_um2, "sigma2_raw_um2": nu.sigma2_raw_um2,
        "sigma2_se_um2": nu.sigma2_se_um2, "p_gap": nu.p_gap,
        "D_first_um2_s": nu.D_first_um2_s, "D_first_se_um2_s": nu.D_first_se_um2_s,
        "dt_s": st.dt_s, "n_positions": st.n_positions, "n_tracks": st.n_tracks,
        "share_censored": float(st.censored.mean()),
        "mean_k": float(k.mean()), "share_k1": float(occ[0]), "share_kN": float(occ[-1]),
        "seconds": time.perf_counter() - t0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="v0")
    ap.add_argument("--sets", nargs="+", default=list(bondkin.SETS), choices=bondkin.SETS)
    ap.add_argument("--movies", nargs="*", help="restrict to these movie ids")
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args(argv)

    consts = load_constants()
    jobs = [(s, m) for s in args.sets for m in bondkin.load_movies(s)["movie_id"]
            if not args.movies or m in args.movies]
    print(f"{now_utc()} baseline {args.version}: {len(jobs)} movies, {args.jobs} workers")
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=args.jobs, verbose=0)(
        delayed(run_movie)(args.version, s, m, consts) for s, m in jobs)
    params = pd.DataFrame(rows)
    save_params(args.version, params)
    wall = time.perf_counter() - t0

    manifest = {
        "version": args.version, "method": "baseline (WP1): windowed D on the ladder, flux-balance rates",
        "created_utc": now_utc(), "code": code_version(),
        "command": "scripts/py scripts/run_baseline.py " + " ".join(argv or sys.argv[1:]),
        "constants_file": str(CONSTANTS_FILE.relative_to(bondkin.REPO_ROOT)), "constants": consts,
        "movies": len(params), "positions": int(params["n_positions"].sum()),
        "wall_seconds": round(wall, 1),
        "flags": {
            "n_sites_provisional_movies": int((params["n_sites_source"] != "condition").sum()),
            "rate_floor_movies": int((params["rate_floor_applied"] != "").sum()),
            "kdig": "placeholder share of kloss, not an estimate",
        },
    }
    (predictions_dir(args.version) / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n")
    print(f"done in {wall:.1f} s: {manifest['positions']} positions; flags {manifest['flags']}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(params.groupby("set")[["kon", "kloss", "D_anchor", "share_changing_steps",
                                     "mean_k", "seconds"]].describe().T.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
