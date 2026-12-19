"""Temporal window construction and feature cache.

make_windows produces, for each position i of each track, a window of W frames
ending at i (padding backwards if the track is shorter than W) and the
corresponding label:
  head "k"       -> bonds[i]              (class 1..N, stored 0-based)
  head "delta_k" -> bonds[i]-bonds[i-1]   (class 0,1,2 = -1,0,+1, clipped)
It also returns track_id and position so deltas can be accumulated per track.
"""

from pathlib import Path

import numpy as np
import polars as pl

from .data import TrackLoader
from .features import FeatureExtractor

FEAT_COLS = ["D_s", "v", "msd1", "msd2"]
CACHE = Path(__file__).resolve().parents[2] / "outputs" / "lstm" / "cache"


def cached_features(loader: TrackLoader, movie_id: str, split: str) -> pl.DataFrame:
    """Per-position features for a movie, cached in outputs/lstm/cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{split}_{movie_id}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    fx = FeatureExtractor()
    feats = fx.per_position(loader.load(movie_id, split))
    feats.write_parquet(path)
    return feats


def make_windows(feats: pl.DataFrame, W: int, head: str):
    """Per-position windows. Returns (X, y, track_id, pos, bonds)."""
    Xs, ys, tids, poss, bs = [], [], [], [], []
    for _key, g in feats.group_by("track_id", maintain_order=True):
        g = g.sort("frame")
        F = g.select(FEAT_COLS).to_numpy().astype(np.float32)
        b = g["bonds"].to_numpy().astype(np.int64)
        tid = int(g["track_id"][0])
        n = len(F)
        for i in range(n):
            lo = max(0, i - W + 1)
            win = F[lo : i + 1]
            if len(win) < W:
                win = np.concatenate(
                    [np.repeat(win[:1], W - len(win), axis=0), win], axis=0
                )
            Xs.append(win)
            if head == "k":
                ys.append(b[i] - 1)  # class 0..N-1
            else:
                # delta clipped to +-1 (single-event dynamics); +-2/+-3 are
                # frame-gap artifacts (~0.2% of positions)
                delta = min(max(int(b[i] - b[i - 1]), -1), 1) if i > 0 else 0
                ys.append(delta + 1)  # class 0..2 = delta -1,0,+1
            tids.append(tid)
            poss.append(i)
            bs.append(b[i])
    return (
        np.array(Xs, dtype=np.float32),
        np.array(ys, dtype=np.int64),
        np.array(tids, dtype=np.int64),
        np.array(poss, dtype=np.int64),
        np.array(bs, dtype=np.int64),
    )
