"""Readers for the challenge 2.11 dataset. Read-only: nothing here writes under data/raw/."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _root(root: Path | None) -> Path:
    from . import DATA_ROOT

    return Path(root) if root is not None else DATA_ROOT


def _check_set(subset: str) -> None:
    from . import SETS

    if subset not in SETS:
        raise ValueError(f"unknown set {subset!r}; expected one of {SETS}")


def load_conditions(root: Path | None = None) -> pd.DataFrame:
    """The 15 known experimental conditions (conditions.csv), indexed by condition_id."""
    return pd.read_csv(_root(root) / "conditions.csv").set_index("condition_id")


def load_movies(subset: str, root: Path | None = None, *, with_conditions: bool = True) -> pd.DataFrame:
    """movies.csv of one set, one row per movie.

    With ``with_conditions`` the known condition columns are joined where a condition_id exists
    (data/ and the examples). Test movies have no condition_id: their condition columns stay NaN.
    """
    _check_set(subset)
    movies = pd.read_csv(_root(root) / subset / "movies.csv")
    movies.insert(0, "set", subset)
    if with_conditions and "condition_id" in movies:
        cond = load_conditions(root).drop(columns=["dt_s"])  # dt_s is already per movie
        movies = movies.join(cond, on="condition_id")
    return movies


def load_kinetics_truth(root: Path | None = None) -> pd.DataFrame:
    """True kon, koff, kdig (1/s) and D_anchor (µm²/s) of the examples_kinetics movies."""
    return pd.read_csv(_root(root) / "examples_kinetics" / "kinetics.csv")


def tracks_path(subset: str, movie_id: str, root: Path | None = None) -> Path:
    _check_set(subset)
    return _root(root) / subset / "tracks" / f"{movie_id}.parquet"


def load_tracks(subset: str, movie_id: str, root: Path | None = None) -> pd.DataFrame:
    """All positions of one movie, sorted by (track_id, frame).

    Columns: movie_id, track_id, frame, t_s (s), x_um, y_um (µm), plus bonds in examples_bonds.
    """
    df = pd.read_parquet(tracks_path(subset, movie_id, root))
    return df.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
