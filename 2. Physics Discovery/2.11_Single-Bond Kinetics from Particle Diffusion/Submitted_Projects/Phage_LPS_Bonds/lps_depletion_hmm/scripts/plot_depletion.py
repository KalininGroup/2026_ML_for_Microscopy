"""WP5 figure: LPS left on the surface, c(t), from the binding and the landing clock.

    scripts/py scripts/plot_depletion.py --profiles v2d

One panel per movie (one per condition class, chosen in MOVIES): c(t) = 1 − κ A(t) at the
maximum of each clock's profile with its 95 % band (profile-likelihood interval of c_end; the
binding profile divided by ``--temper`` as in production), and
the landing rate in 10 equal time bins relative to its value expected without depletion
(points; Poisson error bars). A(t) is the movie's bond load from the posterior mean k
(bondkin.depletion.bond_load). Writes results/figures/wp5_depletion_clocks.png.
"""

from __future__ import annotations

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import bondkin  # noqa: E402
from bondkin.depletion import (bond_load, kappa_from_c_end, landing_times,  # noqa: E402
                               read_profile)
from bondkin.prep import prepare_movie  # noqa: E402

# one movie per class: reference with kdig > 0 (C09, C06), kdig = 0 (C12), 6× particles (C13),
# 6× LPS (C08), N = 18 (C01), 1/6 particles (C07), 1/6 LPS (C15)
MOVIES = [("examples_kinetics", "SAUJ7P"), ("examples_kinetics", "X6BIQ3"),
          ("examples_kinetics", "FZKVZK"), ("data", "8UY7RY"), ("data", "BA4UGK"),
          ("data", "JIJHW7"), ("data", "DMLCIP"), ("data", "PNW15U")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profiles", default="v2d")
    ap.add_argument("--temper", type=float, default=2.0,
                    help="binding profile divided by this (production since v3c: 1)")
    ap.add_argument("--movies", nargs="*", help="set:movie_id pairs (default: MOVIES)")
    ap.add_argument("--out", default="wp5_depletion_clocks.png",
                    help="file name under results/figures/ (WP9: F4_depletion_clocks.png)")
    args = ap.parse_args(argv)
    movies = [tuple(m.split(":")) for m in args.movies] if args.movies else MOVIES
    cond = pd.concat([bondkin.load_movies(s) for s in bondkin.SETS]).set_index("movie_id")
    truth = bondkin.load_kinetics_truth().set_index("movie_id")
    n = len(movies)
    ncol = 4
    fig, axes = plt.subplots((n + ncol - 1) // ncol, ncol, figsize=(4.2 * ncol, 3.4 * ((n + 3) // 4)),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (s, m) in zip(axes.flat, movies):
        root = bondkin.PROCESSED_DIR / "profiles" / args.profiles / s
        if not (root / f"{m}.json").exists():
            ax.set_title(f"{m}: no profile")
            continue
        js = json.loads((root / f"{m}.json").read_text())
        st = prepare_movie(s, m)
        post = pd.read_parquet(bondkin.PROCESSED_DIR / "posteriors" / js["fit_version"] / s /
                               f"{m}.parquet")
        km = pd.DataFrame({"track_id": st.track_id, "frame": st.frame}).merge(
            post, on=["track_id", "frame"], how="left").k_mean.to_numpy()
        load = bond_load(st, km)
        t = np.linspace(0, st.n_frames * st.dt_s, 200)
        A = load.A_at(t)
        pr = pd.read_csv(root / f"{m}.csv")
        rb = read_profile(pr.c_end, pr.ll_bind / args.temper)   # as used for kdig
        for clock, col in (("bind", "C0"), ("land", "C3")):
            if clock == "bind":
                ch, lo, hi = rb["c_hat"], rb["c_lo"], rb["c_hi"]
            else:
                ch, lo, hi = js[f"{clock}_c_hat"], js[f"{clock}_c_lo"], js[f"{clock}_c_hi"]
            c = lambda ce: 1 - kappa_from_c_end(ce, load) * A  # noqa: E731
            ax.fill_between(t, c(lo), c(hi), color=col, alpha=0.18, lw=0)
            ax.plot(t, c(ch), color=col, lw=1.8,
                    label=f"{'binding' if clock == 'bind' else 'landing'} clock "
                          f"c(T) = {ch:.2f} [{lo:.2f}, {hi:.2f}]")
        T_i, T_end = landing_times(st)
        h, e = np.histogram(T_i, bins=10, range=(0, T_end))
        mid = 0.5 * (e[1:] + e[:-1])
        ref = h.mean() / np.mean(1 - kappa_from_c_end(js["land_c_hat"], load) * load.A_at(mid))
        ax.errorbar(mid, h / ref, yerr=np.sqrt(h) / ref, fmt="o", ms=3, color="C3", alpha=0.6,
                    label="landings / expected at c = 1")
        r = cond.loc[m]
        tr = (f"; true kdig {truth.loc[m, 'kdig']:.4f}" if m in truth.index else "")
        ax.set_title(f"{m} ({r.get('condition_id', 'test')}), {st.n_tracks} tracks{tr}",
                     fontsize=9)
        ax.axhline(1, color="0.5", lw=0.6, ls=":")
        ax.legend(fontsize=6.5, loc="lower left")
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time in the movie t (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("relative LPS left c(t)")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes[0, 0].set_ylim(0.3, 1.25)
    fig.suptitle(f"WP5: LPS depletion from two clocks ({n} movies; model c = 1 − κ·A(t), "
                 f"bands = 95 % profile intervals, binding profile tempered by "
                 f"{args.temper:g})", fontsize=10)
    fig.tight_layout()
    out = bondkin.REPO_ROOT / "results" / "figures" / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
