"""Tracks of one movie -> per-position step arrays (bookkeeping only, no estimation).

Conventions (binding for every module that consumes :class:`MovieSteps`):

- Positions are sorted by (track_id, frame). ``row_index[i]`` is the row of sorted position ``i``
  in the movie's tracks file, so any per-position answer can be put back in file order.
- A *step* ends at a position: step ``i`` joins positions ``i - 1`` and ``i`` of the same track.
  Step arrays have one entry per position. At the first position of a track there is no step:
  ``is_step`` is False and ``dframe``, ``dt_step_s``, ``dx_um``, ``dy_um``, ``r2_um2`` are 0.
  No step ever joins two tracks.
- The duration of a step is ``(frame_i - frame_{i-1}) * dt_s`` with the movie's own ``dt_s``.
  Consecutive rows are not assumed to be consecutive frames (gaps exist, docs/02-dataset.md).
- Frames run from 1 to ``n_frames - 1`` (frame 0 is never observed: verified in 156/156 movies).
  A track is right-censored when its last position is at frame ``n_frames - 1``; otherwise
  ``frames_after_end`` frames of the movie follow its last position (R in 07 § 3.5).

Units: positions µm, times s, squared displacements µm².

Caching: the plan (04 § 6, WP1) foresaw an ``.npz`` cache under ``data/interim/steps/``. Reading
the largest tracks file (1.77 M positions, dt = 0.2 s) takes 0.04 s and building the arrays a few
tens of milliseconds, so the cache would save nothing and is not built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("track_id", "frame", "x_um", "y_um")


@dataclass(eq=False)
class MovieSteps:
    """Per-position and per-track arrays of one movie (see the module docstring).

    Per position (length ``n_positions``): ``track_id``, ``frame``, ``x_um``, ``y_um``,
    ``row_index``, ``bonds`` (true k, examples_bonds only, else None), ``dframe``,
    ``dt_step_s`` (s), ``dx_um``, ``dy_um`` (µm), ``r2_um2`` (µm²).
    Per track (length ``n_tracks``): ``track_ids``, ``first_frame``, ``last_frame``, ``n_pos``,
    ``censored``, ``frames_after_end``; ``track_start`` has length ``n_tracks + 1`` (offsets).
    """

    set_name: str
    movie_id: str
    dt_s: float
    n_frames: int
    label_fraction: float
    n_sites: int | None
    condition_id: str | None

    track_id: np.ndarray
    frame: np.ndarray
    x_um: np.ndarray
    y_um: np.ndarray
    row_index: np.ndarray
    bonds: np.ndarray | None

    dframe: np.ndarray
    dt_step_s: np.ndarray
    dx_um: np.ndarray
    dy_um: np.ndarray
    r2_um2: np.ndarray

    track_start: np.ndarray
    track_ids: np.ndarray
    first_frame: np.ndarray
    last_frame: np.ndarray
    n_pos: np.ndarray
    censored: np.ndarray
    frames_after_end: np.ndarray

    is_step: np.ndarray = field(init=False)
    track_index: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.is_step = self.dframe > 0
        self.track_index = np.repeat(np.arange(self.n_tracks), self.n_pos)

    @property
    def n_positions(self) -> int:
        return int(self.frame.size)

    @property
    def n_tracks(self) -> int:
        return int(self.track_ids.size)

    @property
    def n_steps(self) -> int:
        return self.n_positions - self.n_tracks

    def track_slice(self, j: int) -> slice:
        """Positions of the j-th track (sorted order)."""
        return slice(int(self.track_start[j]), int(self.track_start[j + 1]))

    def to_file_order(self, values: np.ndarray) -> np.ndarray:
        """Reorder a per-position array from sorted order to the row order of the tracks file."""
        out = np.empty_like(values)
        out[self.row_index] = values
        return out


def steps_from_tracks(
    tracks: pd.DataFrame,
    dt_s: float,
    n_frames: int,
    *,
    set_name: str = "",
    movie_id: str = "",
    label_fraction: float = float("nan"),
    n_sites: int | None = None,
    condition_id: str | None = None,
) -> MovieSteps:
    """Build :class:`MovieSteps` from a tracks table (any row order).

    ``tracks`` needs ``track_id``, ``frame``, ``x_um``, ``y_um`` (µm); ``t_s`` (s) is checked
    against ``frame * dt_s`` when present and ``bonds`` is carried along when present.
    ``dt_s`` is the movie's frame interval (s), ``n_frames`` its number of frames.
    Raises ValueError on duplicated (track_id, frame), frames outside 1…n_frames − 1, or
    ``t_s`` inconsistent with ``frame * dt_s``.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in tracks]
    if missing:
        raise ValueError(f"{movie_id}: tracks lack columns {missing}")
    if not dt_s > 0:
        raise ValueError(f"{movie_id}: dt_s must be > 0, got {dt_s}")
    if len(tracks) == 0:
        raise ValueError(f"{movie_id}: no positions")

    tid_raw = tracks["track_id"].to_numpy(np.int64)
    fr_raw = tracks["frame"].to_numpy(np.int64)
    order = np.lexsort((fr_raw, tid_raw))
    tid = tid_raw[order]
    fr = fr_raw[order]
    x = tracks["x_um"].to_numpy(np.float64)[order]  # float32 in the files; difference in float64
    y = tracks["y_um"].to_numpy(np.float64)[order]

    new = np.empty(tid.size, bool)
    new[0] = True
    new[1:] = tid[1:] != tid[:-1]
    dframe = np.zeros(tid.size, np.int64)
    dframe[1:] = fr[1:] - fr[:-1]
    dframe[new] = 0
    if np.any(dframe[~new] <= 0):
        raise ValueError(f"{movie_id}: duplicated (track_id, frame) rows")
    if fr.min() < 1 or fr.max() > n_frames - 1:
        raise ValueError(f"{movie_id}: frames outside 1..{n_frames - 1}: {fr.min()}..{fr.max()}")
    if "t_s" in tracks:
        t_s = tracks["t_s"].to_numpy(np.float64)[order]
        if not np.allclose(t_s, fr * dt_s, rtol=1e-9, atol=1e-6):
            raise ValueError(f"{movie_id}: t_s differs from frame * dt_s")

    dx = np.zeros_like(x)
    dy = np.zeros_like(y)
    dx[1:] = x[1:] - x[:-1]
    dy[1:] = y[1:] - y[:-1]
    dx[new] = 0.0
    dy[new] = 0.0

    starts = np.flatnonzero(new)
    track_start = np.append(starts, tid.size).astype(np.int64)
    n_pos = np.diff(track_start)
    last_frame = fr[track_start[1:] - 1]

    bonds = tracks["bonds"].to_numpy(np.int64)[order] if "bonds" in tracks else None

    return MovieSteps(
        set_name=set_name,
        movie_id=movie_id,
        dt_s=float(dt_s),
        n_frames=int(n_frames),
        label_fraction=float(label_fraction),
        n_sites=None if n_sites is None else int(n_sites),
        condition_id=condition_id,
        track_id=tid,
        frame=fr,
        x_um=x,
        y_um=y,
        row_index=order.astype(np.int64),
        bonds=bonds,
        dframe=dframe,
        dt_step_s=dframe * float(dt_s),
        dx_um=dx,
        dy_um=dy,
        r2_um2=dx * dx + dy * dy,
        track_start=track_start,
        track_ids=tid[starts],
        first_frame=fr[starts],
        last_frame=last_frame,
        n_pos=n_pos,
        censored=last_frame == n_frames - 1,
        frames_after_end=(n_frames - 1 - last_frame).astype(np.int64),
    )


def movie_info(set_name: str, movie_id: str, root: Path | None = None) -> pd.Series:
    """The movies.csv row of one movie, joined with its condition where one is known."""
    from .io import load_movies

    movies = load_movies(set_name, root).set_index("movie_id")
    if movie_id not in movies.index:
        raise KeyError(f"{movie_id} not in {set_name}/movies.csv")
    return movies.loc[movie_id]


def prepare_movie(set_name: str, movie_id: str, root: Path | None = None) -> MovieSteps:
    """Read one movie and return its :class:`MovieSteps`.

    ``n_sites`` is the condition's N (``max_multivalency``) where a condition is known
    (data/ and the examples) and None for test movies, whose N must be inferred.
    """
    from .io import tracks_path

    info = movie_info(set_name, movie_id, root)
    cond = info.get("condition_id")
    has_cond = isinstance(cond, str) and cond != ""
    n_sites = int(info["max_multivalency"]) if has_cond else None
    # Raw file order (not io.load_tracks, which re-sorts): row_index must point at file rows.
    tracks = pd.read_parquet(tracks_path(set_name, movie_id, root))
    return steps_from_tracks(
        tracks,
        float(info["dt_s"]),
        int(info["n_frames"]),
        set_name=set_name,
        movie_id=movie_id,
        label_fraction=float(info["label_fraction"]),
        n_sites=n_sites,
        condition_id=cond if has_cond else None,
    )


def thin_steps(steps: MovieSteps, factor: int) -> MovieSteps:
    """Keep every ``factor``-th frame of each track (counted from its first position) and its
    last position, for likelihood work where the fine time resolution carries little extra
    information (WP5: the depletion profile of dt = 0.2 s movies). The first and last positions
    are kept, so landing, censoring and the end vectors are unchanged; steps then span about
    ``factor`` frames (the HMM tables cover any Δframe). ``bonds`` is not carried."""
    if factor <= 1:
        return steps
    first = steps.first_frame[steps.track_index]
    last = steps.last_frame[steps.track_index]
    keep = ((steps.frame - first) % factor == 0) | (steps.frame == last)
    df = pd.DataFrame({"track_id": steps.track_id[keep], "frame": steps.frame[keep],
                       "x_um": steps.x_um[keep], "y_um": steps.y_um[keep]})
    return steps_from_tracks(df, steps.dt_s, steps.n_frames, set_name=steps.set_name,
                             movie_id=steps.movie_id, label_fraction=steps.label_fraction,
                             n_sites=steps.n_sites, condition_id=steps.condition_id)
