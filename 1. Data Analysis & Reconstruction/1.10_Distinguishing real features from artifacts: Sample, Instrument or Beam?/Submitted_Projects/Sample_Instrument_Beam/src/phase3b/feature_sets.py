"""Named feature sets.

Frozen sets come exclusively from the frozen 26-feature schema.  The optional
Phase 3B supplementary diagnostics (``S``) are read from a separate, clearly
labelled table and never modify the frozen columns.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.phase3b.config import FEATURES_DIR
from src.phase3b.data import Dataset, load_dev, load_schema, load_test

CONTINGENCY_OPTICAL_TEMPORAL = [
    "ctf_radial_step_score",
    "fourier_quadrupole_step",
    "step_vs_dose_trajectory_evidence",
]

SUPPLEMENTARY_DEV = FEATURES_DIR / "dev_features_supplementary.csv"
SUPPLEMENTARY_TEST = FEATURES_DIR / "test_features_supplementary.csv"


@lru_cache(maxsize=4)
def _supplementary(split: str) -> pd.DataFrame | None:
    path = SUPPLEMENTARY_DEV if split == "dev" else SUPPLEMENTARY_TEST
    if not path.exists():
        return None
    table = pd.read_csv(path, dtype={"case": str})
    from src.phase3b.supplementary import SUPPLEMENTARY_FEATURES

    return table[["case", *SUPPLEMENTARY_FEATURES]]


def feature_names(name: str) -> list[str]:
    schema = load_schema()
    if name == "P2_20":
        return list(schema["phase2"])
    if name == "F26":
        return list(schema["numeric"])
    if name == "F23_contingency":
        return list(schema["phase2"]) + CONTINGENCY_OPTICAL_TEMPORAL
    from src.phase3b.supplementary import SUPPLEMENTARY_FEATURES

    if name == "S":
        return list(SUPPLEMENTARY_FEATURES)
    if name == "F26_S":
        return list(schema["numeric"]) + list(SUPPLEMENTARY_FEATURES)
    if name == "P2_20_S":
        return list(schema["phase2"]) + list(SUPPLEMENTARY_FEATURES)
    raise ValueError(f"Unknown feature set {name}")


def _subset(data: Dataset, names: list[str]) -> Dataset:
    return Dataset(data.cases, data.specimen, data.X[names].copy(), data.y, names)


def load_dev_dataset(name: str) -> Dataset:
    names = feature_names(name)
    extra = _supplementary("dev") if any(n not in load_schema()["numeric"] for n in names) else None
    return _subset(load_dev(extra=extra), names)


def load_test_dataset(name: str) -> Dataset:
    names = feature_names(name)
    extra = _supplementary("test") if any(n not in load_schema()["numeric"] for n in names) else None
    return _subset(load_test(extra=extra), names)
