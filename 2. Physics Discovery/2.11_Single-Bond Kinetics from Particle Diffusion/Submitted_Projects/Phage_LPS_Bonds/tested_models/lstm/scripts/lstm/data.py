"""Track movie loading (parquet) with in-memory cache.

A movie = one parquet file with columns movie_id, track_id, frame, t_s,
x_um, y_um (and bonds only in examples_bonds). Splits are the public/ folders:
data, test, examples_bonds, examples_kinetics.
"""

import os
from pathlib import Path

import polars as pl

# Data root (the public/ folder). The P1_DATOS env var wins; otherwise the
# repo's data/ folder.
PUBLIC = Path(
    os.environ.get(
        "P1_DATOS",
        str(
            Path(__file__).resolve().parents[2]
            / "data"
            / "Phage_tracking_kinetics_hackaton"
            / "public"
        ),
    )
)

# Columns every track movie must have (bonds is optional, only examples_bonds).
BASE_COLS = {"movie_id", "track_id", "frame", "t_s", "x_um", "y_um"}


class TrackLoader:
    """Reads track movies and caches them in memory during the session."""

    def __init__(self, root: Path = PUBLIC) -> None:
        self.root = Path(root)
        self._cache: dict[str, pl.DataFrame] = {}

    def path(self, movie_id: str, split: str = "data") -> Path:
        return self.root / split / "tracks" / f"{movie_id}.parquet"

    def load(self, movie_id: str, split: str = "data") -> pl.DataFrame:
        """Return the movie (cached in memory)."""
        key = f"{split}/{movie_id}"
        if key not in self._cache:
            self._cache[key] = pl.read_parquet(self.path(movie_id, split))
        return self._cache[key]

    def check(
        self, movie_id: str, split: str = "data"
    ) -> tuple[set[str], int, list[str]]:
        """Verify schema and row count. Returns (missing, rows, columns)."""
        df = self.load(movie_id, split)
        missing = BASE_COLS - set(df.columns)
        return missing, len(df), df.columns
