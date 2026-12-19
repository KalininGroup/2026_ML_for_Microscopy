"""Experiment: does mobility (D) depend on the maximum number of bonds N?

PREDICTION (written before running, method predicts -> verifies):
  In pairs of conditions with the same particle and same concentrations, the
  N=18 movies should have LOWER D than the N=6 ones. Reason: with more binding
  sites available, each particle holds more bonds on average (mean k ~ N*p,
  with p = kon*c/(kon*c+koff+kdig)), and diffusion drops with the number of
  bonds (D ~ k^-0.82, measured in examples_bonds). If the prediction fails, it
  signals that the hidden parameters (kon/koff/kdig) differ between conditions
  with the same known configuration, which is exactly the trap the report warns
  about.

CLEAN PAIRS (only N changes; same particle, concentration, dt and noise):
  9NA:  C01 (N=18) vs C09 (N=6)  -> both rel_particle=1.0, rel_lps=1.0
  P22:  C03 (N=18) vs C14 (N=6)  -> both rel_particle=0.167, rel_lps=1.0

METHOD:
  D per movie with the same estimator as explore2_211.py (lags 1,2,4,8 frames;
  slope of MSD/(4*dt), in um2/s). Summarized with the median of the 5 movies of
  each condition. Note: the estimator assumes contiguous frames within a track;
  the same convention biases both conditions of the pair equally, so the
  comparison remains fair.

OUTPUTS:
  outputs/msd_n_211.csv  (D per movie)  and  figures/2.11/msd_n_211.png
"""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Phage_tracking_kinetics_hackaton" / "public"
OUT = ROOT / "outputs"
FIGS = ROOT / "figures" / "2.11"

# Clean pairs: (condition_id, particle, expected N)
PARES = [
    ("C01", "9NA", 18),
    ("C09", "9NA", 6),
    ("C03", "P22", 18),
    ("C14", "P22", 6),
]

LAGS = (1, 2, 4, 8)  # same lags as explore2_211.py


def load_movie(movie_id: str) -> pl.DataFrame:
    """Read a track movie (movie_id, track_id, frame, t_s, x_um, y_um)."""
    return pl.read_parquet(DATA / "data" / "tracks" / f"{movie_id}.parquet")


def diffusion(df: pl.DataFrame, dt: float, lags=LAGS) -> float:
    """D (um2/s) with the explore2_211.py estimator.

    Regresses squared displacement at each lag through the origin and divides
    by 4*dt (in 2D, MSD(tau) = 4*D*tau*dt).
    """
    num = 0.0
    den = 0
    for _key, g in df.group_by("track_id", maintain_order=True):
        g = g.sort("frame")
        xy = g["x_um", "y_um"].to_numpy()
        n = len(xy)
        for lag in lags:
            if n > lag:
                d2 = ((xy[lag:] - xy[:-lag]) ** 2).sum(axis=1)
                num += lag * d2.sum()
                den += lag * lag * len(d2)
    return num / (4 * dt * den) if den else float("nan")


def main() -> None:
    cond = pl.read_csv(DATA / "conditions.csv")
    movies = pl.read_csv(DATA / "data" / "movies.csv")

    rows = []
    for cid, particle, n_expect in PARES:
        c = cond.filter(pl.col("condition_id") == cid)
        dt = float(c["dt_s"][0])
        noise = c["noise"][0]
        n_real = int(c["max_multivalency"][0])
        mids = movies.filter(pl.col("condition_id") == cid)["movie_id"].to_list()
        for mid in mids:
            d = diffusion(load_movie(mid), dt)
            rows.append(
                {
                    "condition_id": cid,
                    "particle": particle,
                    "N": n_real,
                    "noise": noise,
                    "movie_id": mid,
                    "D_um2s": d,
                }
            )

    res = pl.DataFrame(rows)
    res.write_csv(OUT / "msd_n_211.csv")

    # Per-condition summary (median of the 5 movies)
    summary = (
        res.group_by("condition_id", "particle", "N", "noise")
        .agg(
            pl.col("D_um2s").median().alias("D_median"),
            pl.col("D_um2s").min().alias("D_min"),
            pl.col("D_um2s").max().alias("D_max"),
            pl.len().alias("n_movies"),
        )
        .sort(["particle", "N"], descending=[False, True])
    )

    print("D (um2/s) per condition, median of 5 movies")
    print(summary)
    print()

    # Comparison within each particle pair
    for particle in ("9NA", "P22"):
        sub = summary.filter(pl.col("particle") == particle).sort("N", descending=True)
        n18 = sub.filter(pl.col("N") == 18)["D_median"][0]
        n6 = sub.filter(pl.col("N") == 6)["D_median"][0]
        ratio = n18 / n6
        print(
            f"{particle}: N=18 D_median={n18:.4f}  vs  N=6 D_median={n6:.4f}  "
            f"-> N18/N6 ratio = {ratio:.2f}  "
            f"({'lower' if ratio < 1 else 'higher'} mobility with N=18)"
        )

    plot(summary)


def plot(summary: pl.DataFrame) -> None:
    """Figure: D per movie (points) and median (line) for the 4 pairs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = pl.read_csv(OUT / "msd_n_211.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, particle in zip(axes, ("9NA", "P22")):
        for j, n in enumerate((18, 6)):
            sub = res.filter((pl.col("particle") == particle) & (pl.col("N") == n))
            x = [j + (i - 2) * 0.08 for i in range(len(sub))]
            ax.scatter(x, sub["D_um2s"], label=f"N={n}", s=28, alpha=0.7)
            med = summary.filter((pl.col("particle") == particle) & (pl.col("N") == n))[
                "D_median"
            ][0]
            ax.hlines(med, j - 0.3, j + 0.3, color="black", lw=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["N=18", "N=6"])
        ax.set_title(f"{particle}: C01/C09" if particle == "9NA" else "P22: C03/C14")
        ax.set_ylabel("D (um2/s)")
        ax.legend()
    fig.suptitle(
        "Global mobility vs max multivalency N (points = 5 movies, line = median)"
    )
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "msd_n_211.png", dpi=130)
    print(f"\nFigure saved to {FIGS / 'msd_n_211.png'}")


if __name__ == "__main__":
    main()
