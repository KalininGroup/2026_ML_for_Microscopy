"""Trajectory-level visualisation helpers shared by the interpretation stages."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLEANED, STATES

STATE_COLORS = {"immobile": "#4C78A8", "confined": "#F58518",
                "free": "#54A24B", "directed": "#E45756"}

_SPOT_CACHE: dict[str, pd.DataFrame] = {}
_SEG: pd.DataFrame | None = None


def segments() -> pd.DataFrame:
    global _SEG
    if _SEG is None:
        s = pd.read_parquet(CLEANED / "datasets" / "all" / "segments.parquet")
        if "analysis" in s.columns:
            s = s[s["analysis"] == "All"]
        _SEG = s
    return _SEG


def spots(track_id: str, movie_id: str) -> pd.DataFrame:
    if movie_id not in _SPOT_CACHE:
        if len(_SPOT_CACHE) > 6:
            _SPOT_CACHE.clear()
        _SPOT_CACHE[movie_id] = pd.read_parquet(
            CLEANED / "spots" / f"{movie_id}.parquet")
    d = _SPOT_CACHE[movie_id]
    return d[d.track_id == track_id].sort_values("frame")


def segment_colors(sp: pd.DataFrame, seg: pd.DataFrame) -> np.ndarray:
    """Per-detection colour from the DC-MSS segment labels.

    `start_idx`/`end_idx` are 1-based inclusive indices into the detected
    points, and adjacent segments share their boundary point.
    """
    cols = np.full(len(sp), "0.6", dtype=object)
    for s in seg.itertuples():
        lo, hi = int(s.start_idx) - 1, int(s.end_idx) - 1
        st = getattr(s, "class_final", None)
        if st in STATE_COLORS:
            cols[max(lo, 0):min(hi + 1, len(sp))] = STATE_COLORS[st]
    return cols


def plot_trajectory(ax, sp: pd.DataFrame, seg: pd.DataFrame, title: str = ""):
    ax.plot(sp.x, sp.y, "-", color="0.85", lw=0.7, zorder=1)
    ax.scatter(sp.x, sp.y, s=6, c=list(segment_colors(sp, seg)), zorder=2,
               linewidths=0)
    ax.scatter([sp.x.iloc[0]], [sp.y.iloc[0]], s=40, facecolors="none",
               edgecolors="k", lw=1.0, zorder=3)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=6)


def plot_state_sequence(ax, sp: pd.DataFrame, seg: pd.DataFrame):
    order = {s: i for i, s in enumerate(STATES)}
    for s in seg.itertuples():
        st = getattr(s, "class_final", None)
        if st not in order:
            continue
        lo = min(max(int(s.start_idx) - 1, 0), len(sp) - 1)
        hi = min(max(int(s.end_idx) - 1, 0), len(sp) - 1)
        ax.plot([sp.time_s.iloc[lo], sp.time_s.iloc[hi]], [order[st]] * 2,
                lw=6, color=STATE_COLORS[st], solid_capstyle="butt")
    ax.set_yticks(range(len(STATES)), STATES, fontsize=6)
    ax.set_ylim(-0.5, len(STATES) - 0.5)
    ax.set_xlabel("time (s)", fontsize=7)
    ax.tick_params(labelsize=6)


def track_msd(sp: pd.DataFrame, dt: float, max_lag_s: float = 0.4
              ) -> dict[int, tuple[float, float, int]]:
    """MSD by exact frame lag. Gaps are spanned, never interpolated."""
    fr = sp.frame.to_numpy()
    xy = sp[["x", "y"]].to_numpy()
    out = {}
    pos_of = {f: i for i, f in enumerate(fr)}
    kmax = max(1, int(round(max_lag_s / dt)))
    for k in range(1, kmax + 1):
        a, b = [], []
        for i, f in enumerate(fr):
            j = pos_of.get(f + k)
            if j is not None:
                a.append(i)
                b.append(j)
        if len(a) < 3:
            continue
        d = xy[b] - xy[a]
        out[k] = (k * dt, float((d ** 2).sum(1).mean()), len(a))
    return out


def ensemble_msd(ids, meta, qc, max_lag_s: float = 0.4,
                 max_tracks: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids)
    if len(ids) > max_tracks:
        ids = rng.choice(ids, max_tracks, replace=False)
    acc: dict[int, list[tuple[float, float]]] = {}
    for tid in ids:
        dt = float(qc.loc[tid, "frame_interval_s"])
        sp = spots(tid, meta.loc[tid, "movie_id"])
        if len(sp) < 3:
            continue
        for k, (lag, msd, n) in track_msd(sp, dt, max_lag_s).items():
            acc.setdefault(k, []).append((lag, msd))
    rows = []
    for k in sorted(acc):
        v = acc[k]
        rows.append({"frame_lag": k, "lag_s": float(np.mean([a for a, _ in v])),
                     "msd_um2": float(np.mean([b for _, b in v])),
                     "msd_median_um2": float(np.median([b for _, b in v])),
                     "n_tracks": len(v)})
    return pd.DataFrame(rows)
