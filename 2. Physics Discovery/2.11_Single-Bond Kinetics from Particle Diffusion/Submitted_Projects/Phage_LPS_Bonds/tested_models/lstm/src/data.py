"""Acceso a los datos del reto 2.11: películas, metadatos, condiciones y verdades.

Una película es un parquet `tracks/<movie_id>.parquet` con las columnas
movie_id, track_id, frame, t_s, x_um, y_um (y `bonds` solo en examples_bonds).
Los metadatos salen de `<split>/movies.csv`; la condición experimental de
`conditions.csv` (desconocida en test).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
# La variable P1_DATOS manda; si no, la carpeta data/ del repo.
PUBLIC = Path(
    os.environ.get(
        "P1_DATOS", str(ROOT / "data" / "Phage_tracking_kinetics_hackaton" / "public")
    )
)

Split = Literal["data", "test", "examples_bonds", "examples_kinetics"]
SubmitSplit = Literal["data", "test"]
TRACK_COLS = ["movie_id", "track_id", "frame", "t_s", "x_um", "y_um"]
PARAM_NAMES = ("kon", "koff", "kdig", "D_anchor")


@dataclass(frozen=True)
class Condition:
    """Una fila de conditions.csv: lo que se sabe del experimento."""

    condition_id: str
    particle: str
    max_multivalency: int
    rel_particle_conc: float
    rel_lps_conc: float
    dt_s: float
    movie_s: float
    field_um: float
    noise: str


@dataclass(frozen=True)
class KineticParams:
    """Parámetros cinéticos de una película (lo que puntúa `score.py params`)."""

    kon: float
    koff: float
    kdig: float
    D_anchor: float

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in PARAM_NAMES}


@dataclass(frozen=True)
class MovieMeta:
    """Metadatos de movies.csv; `condition` es None en test y en modo ciego."""

    movie_id: str
    split: Split
    dt_s: float
    n_frames: int
    label_fraction: float
    n_tracks: int
    condition: Condition | None = None


@dataclass(frozen=True)
class Movie:
    """Una película con sus tracks y, si las hay, sus verdades.

    `tracks` incluye la columna `bonds` solo en examples_bonds; `kinetics` solo
    existe en examples_kinetics. `blind()` quita todo lo que no se conoce en test.
    """

    meta: MovieMeta
    tracks: pl.DataFrame
    kinetics: KineticParams | None = None

    @property
    def movie_id(self) -> str:
        return self.meta.movie_id

    @property
    def has_bonds(self) -> bool:
        return "bonds" in self.tracks.columns

    def blind(self) -> Movie:
        """Versión sin etiquetas ni condición, igual a lo que se ve en test."""
        return Movie(
            meta=replace(self.meta, condition=None),
            tracks=self.tracks.select(TRACK_COLS),
            kinetics=None,
        )


class DataRepository:
    """Lee películas y tablas de `public/`; cachea las tablas pequeñas."""

    def __init__(self, root: Path = PUBLIC) -> None:
        self.root = Path(root)
        self._tables: dict[str, pl.DataFrame] = {}

    def _csv(self, rel: str) -> pl.DataFrame:
        """Lee un CSV de public/ una sola vez por repositorio."""
        if rel not in self._tables:
            self._tables[rel] = pl.read_csv(self.root / rel)
        return self._tables[rel]

    @property
    def score_path(self) -> Path:
        return self.root / "score.py"

    def tracks_dir(self, split: Split) -> Path:
        return self.root / split / "tracks"

    def conditions(self) -> dict[str, Condition]:
        df = self._csv("conditions.csv")
        return {r["condition_id"]: Condition(**r) for r in df.iter_rows(named=True)}

    def movies_table(self, split: Split) -> pl.DataFrame:
        return self._csv(f"{split}/movies.csv")

    def movie_ids(self, split: Split) -> list[str]:
        return self.movies_table(split)["movie_id"].to_list()

    def meta(self, movie_id: str, split: Split) -> MovieMeta:
        rows = self.movies_table(split).filter(pl.col("movie_id") == movie_id)
        if rows.height != 1:
            raise KeyError(f"{movie_id} no está en {split}/movies.csv")
        r = rows.row(0, named=True)
        cid = r.get("condition_id")
        return MovieMeta(
            movie_id=movie_id,
            split=split,
            dt_s=float(r["dt_s"]),
            n_frames=int(r["n_frames"]),
            label_fraction=float(r["label_fraction"]),
            n_tracks=int(r["n_tracks"]),
            condition=self.conditions()[cid] if cid else None,
        )

    def kinetics_truth(self) -> dict[str, KineticParams]:
        df = self._csv("examples_kinetics/kinetics.csv")
        return {
            r["movie_id"]: KineticParams(**{k: r[k] for k in PARAM_NAMES})
            for r in df.iter_rows(named=True)
        }

    def load(self, movie_id: str, split: Split) -> Movie:
        tracks = pl.read_parquet(self.tracks_dir(split) / f"{movie_id}.parquet")
        truth = self.kinetics_truth() if split == "examples_kinetics" else {}
        return Movie(self.meta(movie_id, split), tracks, truth.get(movie_id))

    def movies(self, split: Split, limit: int | None = None) -> Iterator[Movie]:
        for mid in self.movie_ids(split)[:limit]:
            yield self.load(mid, split)

    def template(self, split: SubmitSplit) -> pl.DataFrame:
        return pl.read_csv(self.root / f"submission_template_{split}.csv")
