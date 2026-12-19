"""Preprocessing v2: per-position features for the LSTM and HMM routes (2.11).

Fixes the three problems measured in the v1 features (features.py) and adds the
per-movie scale:

1. Frame gaps. A step from row j to row j+1 of a track spans
   s = frame[j+1] - frame[j] frames (s > 1 in 1 to 4 % of the steps of the bond
   examples). Every estimate uses the real elapsed time, so a gap no longer
   inflates the local diffusion (v1: +7 to 19 % at those positions).
2. Track edges. The local diffusion is the maximum likelihood estimate over the
   steps of a window around each position,
       D_loc = sum(d2) / (4 dt sum(s)),
   truncated at the ends of the track (fewer steps, no bias; v1 gave 0 at the
   last position).
3. Per-movie scale. D_loc is divided by the movie anchor D_ini, the same
   estimator over the steps of the first `ini_s` seconds of every track (just
   after landing, k ~ 1). Since D ~ 1/k, z = ln(D_loc / D_ini) ~ -ln k in every
   movie (the v1 levels drift by about 1.3 bond steps between movies).

It also works without the `bonds` column (data/ and test/), takes dt from
movies.csv and gives each position its track context (time since the track
start, time to its end, censored by the end of the movie).

Standardisation (mean and sd of the inputs) belongs to each training fold, so
it is not done here. fit_levels and to_k map a log feature to the bonds scale
with the per-k medians of labelled movies (LOOV check and animation).

Usage (from the repo root):
    uv run python -m scripts.lstm.preprocess
    uv run python -m scripts.lstm.preprocess --split data --movies DV6T6B JRFP8K
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from .data import TrackLoader
from .dataset import CACHE as V1_CACHE
from .features import FeatureExtractor

BOND_MOVIES = ["8PXAOX", "BWPU3Z", "9HV39E"]  # examples_bonds, all N=6
HALF = 5  # steps on each side of a position (window of 2 * HALF steps)
INI_S = 4.0  # seconds after landing that define the anchor D_ini (k ~ 1)
FLOOR = 0.02  # floor of D_step / D_ini before the log (d2 is exponential)
END_MARGIN_S = 10.0  # a track ending this close to the movie end is censored
LOG_STEP = 0.285  # mean log step between bond levels (unit of the dispersion)


@dataclass
class MovieStats:
    """Per-movie quantities computed by preprocess()."""

    movie_id: str
    dt: float
    rows: int
    tracks: int
    gap_share: float  # share of the steps that skip frames
    D_ini: float  # um^2/s, anchor from the first INI_S seconds of every track
    n_ini: int  # steps behind D_ini
    sigma2: float  # um^2 per coordinate: minus the lag-1 step covariance


def movie_meta(root: Path, movie_id: str, split: str) -> dict:
    """The movie's row of <split>/movies.csv (dt_s, n_frames, ...)."""
    row = pl.read_csv(root / split / "movies.csv").filter(
        pl.col("movie_id") == movie_id
    )
    if row.is_empty():
        raise KeyError(f"{movie_id} is not in {split}/movies.csv")
    return row.row(0, named=True)


def preprocess(
    df: pl.DataFrame,
    dt: float,
    n_frames: int,
    half: int = HALF,
    ini_s: float = INI_S,
) -> tuple[pl.DataFrame, MovieStats]:
    """Per-position features of one movie (the bonds column is optional).

    Returns one row per position, sorted by track and frame, and the stats.
    """
    df = df.sort(["track_id", "frame"])
    tid = df["track_id"].to_numpy()
    fr = df["frame"].to_numpy().astype(np.int64)
    x = df["x_um"].to_numpy().astype(np.float64)
    y = df["y_um"].to_numpy().astype(np.float64)
    n = len(df)

    # Rows [a, b) of the track of every row.
    starts = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
    lengths = np.diff(np.r_[starts, n])
    a = np.repeat(starts, lengths)
    b = a + np.repeat(lengths, lengths)

    # Step j goes from row j to row j+1 and only exists inside a track.
    inside = np.arange(n - 1) < b[:-1] - 1
    dx = np.diff(x)
    dy = np.diff(y)
    s = np.where(inside, np.diff(fr), 0)
    d2 = np.where(inside, dx**2 + dy**2, 0.0)

    # Local diffusion: maximum likelihood over the steps [i - half, i + half)
    # clipped to the track (cumulative sums instead of a loop per position).
    i = np.arange(n)
    lo = np.maximum(i - half, a)
    hi = np.minimum(i + half, b - 1)
    cd2 = np.r_[0.0, np.cumsum(d2)]
    cs = np.r_[0, np.cumsum(s)]
    span = cs[hi] - cs[lo]
    D_loc = np.full(n, np.nan)
    ok = span > 0
    D_loc[ok] = (cd2[hi] - cd2[lo])[ok] / (4 * dt * span[ok])

    # Outgoing step of each position (none at the last row of a track).
    s_out = np.r_[s, 0]
    D_step = np.full(n, np.nan)
    has = s_out > 0
    D_step[has] = np.r_[d2, 0.0][has] / (4 * dt * s_out[has])

    # Anchor: steps that start within ini_s seconds of the track start, for
    # tracks that land during the movie (not already there at frame 0).
    t_since = (fr - fr[a]) * dt
    ini = inside & (t_since[:-1] < ini_s) & (fr[a[:-1]] > 0)
    if s[ini].sum() == 0:
        raise ValueError("no landing steps to anchor D_ini")
    D_ini = float(d2[ini].sum() / (4 * dt * s[ini].sum()))

    # Localisation noise: lag-1 covariance of consecutive one-frame steps.
    one = inside & (s == 1)
    pair = one[:-1] & one[1:]
    cov = (dx[:-1] * dx[1:] + dy[:-1] * dy[1:])[pair].mean() / 2 if pair.any() else 0

    last = fr[b - 1]
    keep = ["track_id", "frame", "t_s", "x_um", "y_um", "bonds"]
    out = df.select([c for c in keep if c in df.columns]).with_columns(
        pl.Series("s", s_out),
        pl.Series("D_step", D_step),
        pl.Series("D_loc", D_loc),
        pl.Series("z", np.log(D_loc / D_ini)),
        pl.Series("z_step", np.log(D_step / D_ini + FLOOR)),
        pl.Series("k_phys", D_ini / D_loc),
        pl.Series("t_since_start", t_since),
        pl.Series("t_to_end", (last - fr) * dt),
        pl.Series("censored", (n_frames - 1 - last) * dt <= END_MARGIN_S),
    )
    stats = MovieStats(
        movie_id=str(df["movie_id"][0]) if "movie_id" in df.columns else "",
        dt=dt,
        rows=n,
        tracks=len(starts),
        gap_share=float((s > 1).sum() / max(int(inside.sum()), 1)),
        D_ini=D_ini,
        n_ini=int(ini.sum()),
        sigma2=float(-cov),
    )
    return out, stats


def load_movie(
    loader: TrackLoader, movie_id: str, split: str
) -> tuple[pl.DataFrame, MovieStats]:
    """Preprocess a movie with the dt and length given in its movies.csv."""
    meta = movie_meta(loader.root, movie_id, split)
    df = loader.load(movie_id, split)
    return preprocess(df, float(meta["dt_s"]), int(meta["n_frames"]))


def load_v1(
    loader: TrackLoader, movie_id: str, split: str = "examples_bonds"
) -> pl.DataFrame:
    """v1 features (features.py) of a labelled movie, for comparison.

    Reads the v1 cache when it exists and never writes it (the LSTM sweep reads
    it); otherwise computes the features in memory.
    """
    path = V1_CACHE / f"{split}_{movie_id}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    return FeatureExtractor().per_position(loader.load(movie_id, split))


def fit_levels(values: np.ndarray, bonds: np.ndarray, n_classes: int = 6) -> np.ndarray:
    """Median of a log-scale feature at each true k (k = 1..n_classes).

    Forced to be non-increasing in k: the feature falls as the bonds grow.
    """
    lev = [np.nanmedian(values[bonds == k]) for k in range(1, n_classes + 1)]
    return np.minimum.accumulate(np.array(lev))


def to_k(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Continuous bonds scale by linear interpolation between the k levels.

    Values above the k = 1 level map to 1 and values below the k = n level to n.
    """
    ks = np.arange(1, len(levels) + 1, dtype=np.float64)
    return np.interp(values, levels[::-1], ks[::-1])


def bonds_report(loader: TrackLoader) -> None:
    """v1 vs v2 on the bond examples, without training any model.

    Level dispersion: range across movies of the median feature at each k, in
    units of LOG_STEP. LOOV: per-k levels fitted on two movies, the third one
    predicted by rounding to_k (the heuristic baseline, in log scale).
    """
    feats = {}
    for m in BOND_MOVIES:
        f, _ = load_movie(loader, m, "examples_bonds")
        v1 = load_v1(loader, m).select("track_id", "frame", "D_s")
        feats[m] = f.join(v1, on=["track_id", "frame"], how="left")

    def get(m: str, name: str) -> np.ndarray:
        if name == "v1":
            return np.log(feats[m]["D_s"].to_numpy())
        return feats[m]["z"].to_numpy()

    def bonds(m: str) -> np.ndarray:
        return feats[m]["bonds"].to_numpy()

    print("\nv1 = ln D_s (features.py), v2 = z = ln(D_loc / D_ini)")
    print("feature | level range (steps) | LOOV exact | LOOV MAE | exact per movie")
    for name in ("v1", "v2"):
        lev = np.array([fit_levels(get(m, name), bonds(m)) for m in BOND_MOVIES])
        spread = (lev.max(axis=0) - lev.min(axis=0)).mean() / LOG_STEP
        exact, mae = [], []
        for held in BOND_MOVIES:
            train = [m for m in BOND_MOVIES if m != held]
            levels = fit_levels(
                np.concatenate([get(m, name) for m in train]),
                np.concatenate([bonds(m) for m in train]),
            )
            pred = np.rint(to_k(get(held, name), levels))
            d = np.abs(np.where(np.isnan(pred), 1, pred) - bonds(held))
            exact.append(float((d == 0).mean()))
            mae.append(float(d.mean()))
        per = " ".join(f"{m}={e:.3f}" for m, e in zip(BOND_MOVIES, exact))
        print(
            f"{name:7s} | {spread:19.2f} | {np.mean(exact):10.3f} | "
            f"{np.mean(mae):8.3f} | {per}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocessing v2 (challenge 2.11)")
    ap.add_argument("--split", default="examples_bonds")
    ap.add_argument("--movies", nargs="*", default=None)
    args = ap.parse_args()
    loader = TrackLoader()
    movies = args.movies or (BOND_MOVIES if args.split == "examples_bonds" else [])
    if not movies:
        ap.error("--movies is required for this split")

    for m in movies:
        f, st = load_movie(loader, m, args.split)
        sigma_nm = np.sqrt(max(st.sigma2, 0.0)) * 1000
        print(
            f"{m}: dt={st.dt:g} s, {st.rows} rows, {st.tracks} tracks, "
            f"gaps {st.gap_share:.1%} of the steps, D_ini={st.D_ini:.3f} um2/s "
            f"({st.n_ini} steps), sigma~{sigma_nm:.0f} nm"
        )
        if "bonds" in f.columns:
            med = f.group_by("bonds").agg(pl.col("k_phys").median()).sort("bonds")
            print(
                "  median D_ini/D_loc per true k:",
                dict(zip(med["bonds"].to_list(), med["k_phys"].round(2).to_list())),
            )
    if args.split == "examples_bonds":
        bonds_report(loader)


if __name__ == "__main__":
    main()
