"""Implementación dummy de los contratos: arranque estilo TDD.

Produce una entrega con formato válido pero sin inferencia real, para que el harness
corra de punta a punta contra `score.py` y la evaluación falle (rojo) hasta que se
enchufe un algoritmo de verdad. Los valores no salen de ningún ajuste.
"""

from __future__ import annotations

import polars as pl

from .data import KineticParams, Movie
from .interfaces import BondsEstimator, KineticsEstimator, MultivalencyEstimator


class ConstantMultivalency(MultivalencyEstimator):
    """N fijo (6, la multivalencia más común)."""

    def __init__(self, n: int = 6) -> None:
        self.n = n

    def predict(self, movie: Movie) -> int:
        return self.n


class ConstantBonds(BondsEstimator):
    """El mismo k en todas las posiciones (recortado a 1..N)."""

    def __init__(self, k: int = 1) -> None:
        self.k = k

    def predict(self, movie: Movie, n_binders: int) -> pl.DataFrame:
        k = min(max(self.k, 1), n_binders)
        return movie.tracks.select("track_id", "frame").with_columns(
            bonds=pl.lit(k, dtype=pl.Int64)
        )


class ConstantKinetics(KineticsEstimator):
    """Parámetros fijos de orden de magnitud, iguales para toda película."""

    def __init__(self, params: KineticParams | None = None) -> None:
        self.params = params or KineticParams(
            kon=1e-2, koff=1e-2, kdig=1e-2, D_anchor=1.0
        )

    def predict(
        self, movie: Movie, n_binders: int, bonds: pl.DataFrame
    ) -> KineticParams:
        return self.params
