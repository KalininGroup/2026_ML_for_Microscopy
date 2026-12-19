"""Loading, alignment and validation of the fingerprint tables.

All tables are keyed and aligned by ``track_id``; alignment by row position is
never used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLEANED, DOWN_DIR, RELY_DIR, SCREEN_DIR, STATES


# ----------------------------------------------------------------- cleaned data
def load_cleaned_tracks(population: str = "all") -> pd.DataFrame:
    return pd.read_parquet(CLEANED / "datasets" / population / "tracks.parquet")


def load_cleaned_segments(population: str = "all", analysis: str = "All") -> pd.DataFrame:
    name = "segments_all.parquet" if population == "landing" else "segments.parquet"
    s = pd.read_parquet(CLEANED / "datasets" / population / name)
    return s[s["analysis"] == analysis] if analysis else s


# ------------------------------------------------------------ screening outputs
def load_screen(name: str) -> pd.DataFrame:
    p = SCREEN_DIR / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.read_csv(SCREEN_DIR / f"{name}.csv")


def load_reliability(name: str) -> pd.DataFrame:
    p = RELY_DIR / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.read_csv(RELY_DIR / f"{name}.csv")


def load_downsampling(name: str) -> pd.DataFrame:
    p = DOWN_DIR / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.read_csv(DOWN_DIR / f"{name}.csv")


# ----------------------------------------------------- augmented fingerprint set
DERIVED_DOC = {
    "D_effective_100ms": ("interpolated_msd_100ms_um2 / (4 * 0.1)",
                          "effective mobility at a 100 ms physical lag (um^2/s)"),
    "D_effective_200ms": ("interpolated_msd_200ms_um2 / (4 * 0.2)",
                          "effective mobility at a 200 ms physical lag (um^2/s)"),
    "D_effective_50ms": ("interpolated_msd_50ms_um2 / (4 * 0.05)",
                         "effective mobility at a 50 ms physical lag (um^2/s)"),
    "step_cv_robust": ("step_um_iqr / step_um_median",
                       "robust step-length variability (dimensionless)"),
    "D_ratio_200_over_100ms": ("D_effective_200ms / D_effective_100ms",
                               "mobility ratio between two physical timescales"),
}


def add_derived(F1: pd.DataFrame) -> pd.DataFrame:
    """Add the derived F1 descriptors used by the fingerprints.

    These are deterministic functions of already-saved columns; nothing is
    re-extracted from coordinates.
    """
    F1 = F1.copy()
    for lag_ms, tau in [(50, 0.05), (100, 0.10), (200, 0.20)]:
        src = f"interpolated_msd_{lag_ms}ms_um2"
        if src in F1:
            F1[f"D_effective_{lag_ms}ms"] = F1[src] / (4.0 * tau)
    if {"step_um_iqr", "step_um_median"}.issubset(F1.columns):
        med = F1["step_um_median"]
        F1["step_cv_robust"] = np.where(med > 0, F1["step_um_iqr"] / med, np.nan)
    if {"D_effective_100ms", "D_effective_200ms"}.issubset(F1.columns):
        a = F1["D_effective_100ms"]
        F1["D_ratio_200_over_100ms"] = np.where(a > 0, F1["D_effective_200ms"] / a, np.nan)
    return F1


class FingerprintSet:
    """Aligned F1/F2/F3/QC/metadata tables for the screening sample."""

    def __init__(self, F1, F2, F3, QC, meta):
        self.F1, self.F2, self.F3, self.QC, self.meta = F1, F2, F3, QC, meta

    @property
    def blocks(self) -> dict[str, pd.DataFrame]:
        return {"F1": self.F1, "F2": self.F2, "F3": self.F3}

    @property
    def index(self) -> pd.Index:
        return self.F1.index

    def column(self, name: str) -> pd.Series:
        """Fetch a column from whichever block provides it (F1 -> F2 -> F3 -> QC)."""
        for df in (self.F1, self.F2, self.F3, self.QC):
            if name in df.columns:
                return df[name]
        raise KeyError(f"column not found in any block: {name}")

    def block_of(self, name: str) -> str:
        for b, df in self.blocks.items():
            if name in df.columns:
                return b
        if name in self.QC.columns:
            return "QC"
        raise KeyError(name)


def load_fingerprints(augmented: bool = True, derived: bool = True) -> FingerprintSet:
    """Load the augmented fingerprint tables, validated and aligned by track_id."""
    src = RELY_DIR if augmented else SCREEN_DIR
    suffix = "_augmented" if augmented else ""
    F1 = pd.read_parquet(src / f"F1{suffix}.parquet")
    F2 = pd.read_parquet(src / f"F2{suffix}.parquet")
    F3 = pd.read_parquet(src / f"F3{suffix}.parquet")
    QC = pd.read_parquet(src / f"QC{suffix}.parquet")
    meta = pd.read_parquet(SCREEN_DIR / "sample_metadata.parquet")

    for name, df in [("F1", F1), ("F2", F2), ("F3", F3), ("QC", QC), ("meta", meta)]:
        if not df.index.is_unique:
            raise ValueError(f"{name}: track_id index is not unique")
        if df.index.name != "track_id":
            raise ValueError(f"{name}: index is {df.index.name!r}, expected 'track_id'")

    ref = F1.index
    for name, df in [("F2", F2), ("F3", F3), ("QC", QC)]:
        if not df.index.equals(ref):
            raise ValueError(f"{name}: index does not match F1")
    missing = ref.difference(meta.index)
    if len(missing):
        raise ValueError(f"metadata missing {len(missing)} track_ids")
    meta = meta.loc[ref]

    if derived:
        F1 = add_derived(F1)
    return FingerprintSet(F1, F2, F3, QC, meta)


# --------------------------------------------------------------------- helpers
def finite_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +/-inf with NaN in numeric columns (availability convention)."""
    out = df.copy()
    num = out.select_dtypes(include=["number"]).columns
    out[num] = out[num].replace([np.inf, -np.inf], np.nan)
    return out


def availability(df: pd.DataFrame) -> pd.Series:
    return 100.0 * finite_frame(df).notna().mean()
