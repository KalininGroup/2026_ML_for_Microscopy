"""FeatureExtractor: per-position features from the trajectories.

Per-position features (one row per frame of each track):
  D_s   smoothed local diffusion (MSD slope through the origin, rolling median)
  v     instantaneous speed |displacement| to the next frame
  msd1  smoothed lag-1 MSD (rolling mean)
  msd2  smoothed lag-2 MSD (rolling mean)

These are the "window features" (rolling statistics) used by the baselines; the
sequence model's temporal window is introduced in Phase 2 (LSTM).
"""

import numpy as np
import polars as pl

LAGS = (1, 2)
SMOOTH_WIN = 9


def _roll_median(a: np.ndarray, win: int) -> np.ndarray:
    n = len(a)
    half = win // 2
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = np.nanmedian(a[lo:hi])
    return out


def _roll_mean(a: np.ndarray, win: int) -> np.ndarray:
    n = len(a)
    half = win // 2
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = np.nanmean(a[lo:hi])
    return out


def _pad(d2: np.ndarray, lag: int, n: int) -> np.ndarray:
    """Align d2 (length n-lag) to positions 0..n-1, padding the tail with nan."""
    arr = np.full(n, np.nan)
    arr[: n - lag] = d2
    return arr


class FeatureExtractor:
    """Compute per-position features for a movie with a bonds column."""

    def __init__(self, lags=LAGS, smooth_win=SMOOTH_WIN) -> None:
        self.lags = tuple(lags)
        self.smooth_win = smooth_win

    def per_position(self, df: pl.DataFrame) -> pl.DataFrame:
        dt = float(df["t_s"][1] - df["t_s"][0]) if len(df) > 1 else 1.0
        track_ids, frames, bonds = [], [], []
        D_s, v, msd1, msd2 = [], [], [], []
        for _key, g in df.group_by("track_id", maintain_order=True):
            g = g.sort("frame")
            xy = g["x_um", "y_um"].to_numpy()
            n = len(xy)
            if n < 2:
                continue
            dx = np.diff(xy[:, 0])
            dy = np.diff(xy[:, 1])
            vv = np.empty(n)
            vv[:-1] = np.hypot(dx, dy)
            vv[-1] = vv[-2]
            # local D: regress squared displacement at each lag through the origin
            num = np.zeros(n)
            den = 0.0
            d2_by_lag = {}
            for lag in self.lags:
                if n > lag:
                    d2 = ((xy[lag:] - xy[:-lag]) ** 2).sum(axis=1)
                    num[: n - lag] += lag * d2
                    den += lag * lag
                    d2_by_lag[lag] = d2
            D_raw = num / (4 * dt * den) if den > 0 else np.full(n, np.nan)
            D_s.append(_roll_median(D_raw, self.smooth_win))
            v.append(vv)
            msd1.append(
                _roll_mean(
                    _pad(d2_by_lag.get(1, np.full(n, np.nan)), 1, n), self.smooth_win
                )
            )
            msd2.append(
                _roll_mean(
                    _pad(d2_by_lag.get(2, np.full(n, np.nan)), 2, n), self.smooth_win
                )
            )
            track_ids.append(np.full(n, g["track_id"][0]))
            frames.append(g["frame"].to_numpy())
            bonds.append(g["bonds"].to_numpy())
        return pl.DataFrame(
            {
                "track_id": np.concatenate(track_ids),
                "frame": np.concatenate(frames),
                "bonds": np.concatenate(bonds).astype(np.int64),
                "D_s": np.concatenate(D_s),
                "v": np.concatenate(v),
                "msd1": np.concatenate(msd1),
                "msd2": np.concatenate(msd2),
            }
        )

    def feature_matrix(self, feats: pl.DataFrame) -> np.ndarray:
        return feats.select(["D_s", "v", "msd1", "msd2"]).to_numpy().astype(np.float64)
