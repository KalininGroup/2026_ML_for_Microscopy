"""Contratos del pipeline: cada algoritmo (v0_hmm, v1_hmm, v2_hmm, LSTM...) los implementa.

Flujo por película, siempre sobre la versión ciega (`Movie.blind()` en evaluación):

    MultivalencyEstimator -> N (6 o 18, `n_binders`)
    BondsEstimator        -> bonds por fila (1..N)
    KineticsEstimator     -> kon, koff, kdig, D_anchor

`fit` recibe películas etiquetadas (examples) y por defecto no hace nada, así un
método no supervisado (HMM) solo implementa `predict`. El harness entrena con
LOOV: nunca ve las etiquetas de la película que evalúa.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from .data import KineticParams, Movie, MovieMeta


class MultivalencyEstimator(ABC):
    """Infiere N, la multivalencia máxima de la película (6 o 18)."""

    def fit(self, movies: Sequence[Movie]) -> None:
        """Ajuste con películas etiquetadas; por defecto no hace nada."""

    @abstractmethod
    def predict(self, movie: Movie) -> int: ...


class BondsEstimator(ABC):
    """Infiere el número de enlaces en cada posición de cada track."""

    def fit(self, movies: Sequence[Movie]) -> None:
        """Ajuste con películas de examples_bonds; por defecto no hace nada."""

    @abstractmethod
    def predict(self, movie: Movie, n_binders: int) -> pl.DataFrame:
        """Devuelve track_id, frame, bonds (entero 1..n_binders), una fila por posición."""


class KineticsEstimator(ABC):
    """Estima los parámetros cinéticos de la película."""

    def fit(self, movies: Sequence[Movie]) -> None:
        """Ajuste con películas de examples_kinetics (traen `kinetics`)."""

    @abstractmethod
    def predict(
        self, movie: Movie, n_binders: int, bonds: pl.DataFrame
    ) -> KineticParams: ...


class Preprocessor(ABC):
    """Convierte los tracks crudos en rasgos por posición (p. ej. preprocesamiento v2)."""

    @abstractmethod
    def transform(self, movie: Movie) -> pl.DataFrame: ...


class Simulator(ABC):
    """Genera películas sintéticas con verdad conocida (bonds y cinética)."""

    @abstractmethod
    def simulate(self, meta: MovieMeta, params: KineticParams, seed: int) -> Movie:
        """Película con columna `bonds` y `kinetics` verdaderos, mismo esquema que public/."""


@dataclass(frozen=True)
class MovieResult:
    """Salida del pipeline para una película: lo que va a la entrega."""

    movie_id: str
    n_binders: int
    bonds: pl.DataFrame
    params: KineticParams


class Pipeline:
    """Compone los 3 estimadores y valida la salida de bonds contra los tracks."""

    def __init__(
        self,
        name: str,
        multivalency: MultivalencyEstimator,
        bonds: BondsEstimator,
        kinetics: KineticsEstimator,
    ) -> None:
        self.name = name
        self.multivalency = multivalency
        self.bonds = bonds
        self.kinetics = kinetics

    def fit(
        self, bond_movies: Sequence[Movie], kinetics_movies: Sequence[Movie]
    ) -> None:
        self.multivalency.fit([*bond_movies, *kinetics_movies])
        self.bonds.fit(bond_movies)
        self.kinetics.fit(kinetics_movies)

    def predict_bonds(self, movie: Movie) -> tuple[int, pl.DataFrame]:
        n = self.multivalency.predict(movie)
        bonds = self.bonds.predict(movie, n)
        check_bonds(movie, bonds, n)
        return n, bonds

    def run(self, movie: Movie) -> MovieResult:
        n, bonds = self.predict_bonds(movie)
        params = self.kinetics.predict(movie, n, bonds)
        return MovieResult(movie.movie_id, n, bonds, params)


def check_bonds(movie: Movie, bonds: pl.DataFrame, n_binders: int) -> None:
    """Falla si bonds no cubre exactamente las filas del track o sale de 1..N."""
    mid = movie.movie_id
    cols = ["track_id", "frame", "bonds"]
    if bonds.columns[:3] != cols:
        raise ValueError(f"{mid}: columnas {bonds.columns}, se esperaba {cols}")
    if bonds.height != movie.tracks.height:
        raise ValueError(
            f"{mid}: {bonds.height} filas, el track tiene {movie.tracks.height}"
        )
    keys = movie.tracks.select("track_id", "frame")
    if keys.join(bonds, on=["track_id", "frame"], how="anti").height:
        raise ValueError(f"{mid}: faltan posiciones (track_id, frame) en bonds")
    b = bonds["bonds"]
    if b.null_count() or not b.dtype.is_integer():
        raise ValueError(f"{mid}: bonds debe ser entero y sin nulos ({b.dtype})")
    if not b.is_between(1, n_binders).all():
        raise ValueError(f"{mid}: bonds fuera de 1..{n_binders}")
