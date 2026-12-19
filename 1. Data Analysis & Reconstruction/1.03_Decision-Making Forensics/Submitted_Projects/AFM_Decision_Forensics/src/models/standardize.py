"""Standardization of the formula terms, fitted on the candidate table and applicable to any windows."""

import pandas as pd

from src.features.sets import LINEAR, POOL, SQUARED


class Standardizer:
    """z-scores of the linear terms and standardized squares, in the order of `POOL`."""

    def __init__(self, table: pd.DataFrame):
        self.mu, self.sd = table[LINEAR].mean(), table[LINEAR].std()
        squares = self._squares(self._linear(table))
        self.sq_mu, self.sq_sd = squares.mean(), squares.std()

    def _linear(self, df: pd.DataFrame) -> pd.DataFrame:
        return (df[LINEAR] - self.mu) / self.sd

    @staticmethod
    def _squares(z: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({f"{f}^2": z[f] ** 2 for f in SQUARED}, index=z.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        z = self._linear(df)
        squares = (self._squares(z) - self.sq_mu) / self.sq_sd
        return pd.concat([z, squares], axis=1)[POOL].fillna(0.0)

    def preferred_value(self, feature: str, a: float, b: float) -> float:
        """Raw value where a·z + b·q(z) peaks (b < 0) or dips (b > 0)."""
        z_star = -a * self.sq_sd[f"{feature}^2"] / (2 * b)
        return self.mu[feature] + z_star * self.sd[feature]
