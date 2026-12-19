"""WP5: landing-clock profile of every movie on the full c_end grid (cheap; no HMM).

    scripts/py scripts/landing_profiles.py --profiles v2

run_profiles.py evaluates the landing clock only where the binding scan went; this evaluates
ℓ_land on the whole grid C_END_GRID (bondkin.depletion.landing_loglik, A(t) from the posterior
mean k of the fit version the profile used) and writes <movie_id>_land.csv beside the profile,
and land_* entries (peak, 95 % interval, drop at c_end = 1) into its JSON summary.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import bondkin
from bondkin.depletion import C_END_GRID, bond_load, landing_loglik, read_profile
from bondkin.prep import prepare_movie

FINE = np.round(np.arange(1.0, 0.0999, -0.01), 2)


def one(root, s: str, m: str) -> str:
    js_path = root / s / f"{m}.json"
    js = json.loads(js_path.read_text())
    st = prepare_movie(s, m)
    post = pd.read_parquet(bondkin.PROCESSED_DIR / "posteriors" / js["fit_version"] / s /
                           f"{m}.parquet")
    km = pd.DataFrame({"track_id": st.track_id, "frame": st.frame}).merge(
        post[["track_id", "frame", "k_mean"]], on=["track_id", "frame"], how="left"
    ).k_mean.to_numpy()
    load = bond_load(st, km)
    grid = np.union1d(C_END_GRID, FINE)[::-1]
    ll = landing_loglik(st, load, grid)
    pd.DataFrame({"c_end": grid, "ll_land": ll}).to_csv(root / s / f"{m}_land.csv",
                                                        index=False, float_format="%.12g")
    r = read_profile(grid, ll)
    js.update({f"land_{k}": v for k, v in r.items()})
    js["land_grid"] = "full (scripts/landing_profiles.py)"
    js_path.write_text(json.dumps(js, indent=1))
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profiles", default="v2")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    root = bondkin.PROCESSED_DIR / "profiles" / args.profiles
    jobs = [(s, f.stem) for s in bondkin.SETS for f in sorted((root / s).glob("*.json"))]
    done = Parallel(n_jobs=args.jobs)(delayed(one)(root, s, m) for s, m in jobs)
    print(f"landing profiles on the full grid: {len(done)} movies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
