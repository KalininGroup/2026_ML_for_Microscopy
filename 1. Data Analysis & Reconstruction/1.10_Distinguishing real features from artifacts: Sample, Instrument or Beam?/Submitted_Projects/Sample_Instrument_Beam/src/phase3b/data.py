"""Data loading, frozen-schema verification and strict case-ID joins."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3b.config import (
    CASES_CSV,
    DEV_LABELS_CSV,
    FEATURES_DIR,
    FROZEN_SCHEMA_JSON,
    ORIGINS,
    PHASE3A_DEV_EXCHANGE_CSV,
    SPECIMENS,
)


class SchemaError(ValueError):
    """Raised when a feature table violates the frozen exchange contract."""


def load_schema(path: Path = FROZEN_SCHEMA_JSON) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    phase2 = [item["name"] for item in raw["original_phase2_numeric_features"]]
    phase3a = [item["name"] for item in raw["retained_phase3a_numeric_features"]]
    order = list(raw["numeric_feature_order"])
    if order != phase2 + phase3a or len(order) != 26 or len(set(order)) != 26:
        raise SchemaError("Frozen schema numeric_feature_order is inconsistent")
    return {
        "name": raw["schema_name"],
        "version": raw["schema_version"],
        "phase2": phase2,
        "phase3a": phase3a,
        "numeric": order,
        "metadata": list(raw["metadata_columns_not_numeric_features"]),
        "status": list(raw["status_columns_not_numeric_features"]),
    }


def verify_feature_table(table: pd.DataFrame, schema: dict, expected_cases: list[str]) -> None:
    """Check the exchange contract: columns, order, keys, dtypes, finiteness, no labels."""
    expected_columns = ["case", "specimen", *schema["numeric"], "phase3a_valid", "phase3a_missing_reason"]
    if list(table.columns) != expected_columns:
        missing = set(expected_columns) - set(table.columns)
        extra = set(table.columns) - set(expected_columns)
        raise SchemaError(f"Column mismatch; missing={sorted(missing)} extra={sorted(extra)}")
    if table["case"].duplicated().any():
        raise SchemaError("Duplicate case identifiers")
    if sorted(table["case"]) != sorted(expected_cases):
        raise SchemaError("Case identifiers do not match the official case list for this split")
    if not set(table["specimen"]).issubset(SPECIMENS):
        raise SchemaError(f"Unknown specimen codes: {set(table['specimen']) - set(SPECIMENS)}")
    numeric = table[schema["numeric"]]
    if not all(np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.integer) for dtype in numeric.dtypes):
        raise SchemaError("Non-numeric value in a frozen numeric column")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        bad = table.loc[~np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1), "case"].tolist()
        raise SchemaError(f"Non-finite frozen feature values for cases {bad}")
    if {"origin", "label", "prediction"} & set(table.columns):
        raise SchemaError("Exchange table must not contain labels or predictions")


def official_cases() -> pd.DataFrame:
    return pd.read_csv(CASES_CSV, dtype={"case": str})


def dev_labels() -> pd.Series:
    labels = pd.read_csv(DEV_LABELS_CSV, dtype=str).set_index("case")["origin"]
    if not set(labels).issubset(ORIGINS):
        raise SchemaError("Unexpected development label value")
    return labels


@dataclass
class Dataset:
    """Feature matrix with aligned case IDs, specimens and (optionally) labels."""

    cases: np.ndarray
    specimen: np.ndarray
    X: pd.DataFrame
    y: np.ndarray | None
    feature_names: list[str]


def load_dev(feature_table: Path = PHASE3A_DEV_EXCHANGE_CSV, extra: pd.DataFrame | None = None) -> Dataset:
    """Load the frozen development exchange table and join labels by case ID only."""
    schema = load_schema()
    table = pd.read_csv(feature_table, dtype={"case": str})
    official = official_cases()
    verify_feature_table(table, schema, official.loc[official.split == "dev", "case"].tolist())
    labels = dev_labels()
    table = table.sort_values("case").reset_index(drop=True)
    X = table[schema["numeric"]].astype(float)
    names = list(schema["numeric"])
    if extra is not None:
        extra = extra.set_index("case").loc[table["case"]].reset_index(drop=True)
        X = pd.concat([X, extra.astype(float)], axis=1)
        names += list(extra.columns)
    y = labels.loc[table["case"]].to_numpy()
    return Dataset(table["case"].to_numpy(), table["specimen"].to_numpy(), X, y, names)


def load_test(feature_table: Path | None = None, extra: pd.DataFrame | None = None) -> Dataset:
    """Load the frozen-schema test table; never reads any label source."""
    schema = load_schema()
    feature_table = feature_table or FEATURES_DIR / "test_features_frozen26.csv"
    table = pd.read_csv(feature_table, dtype={"case": str})
    official = official_cases()
    verify_feature_table(table, schema, official.loc[official.split == "test", "case"].tolist())
    table = table.sort_values("case").reset_index(drop=True)
    X = table[schema["numeric"]].astype(float)
    names = list(schema["numeric"])
    if extra is not None:
        extra = extra.set_index("case").loc[table["case"]].reset_index(drop=True)
        X = pd.concat([X, extra.astype(float)], axis=1)
        names += list(extra.columns)
    return Dataset(table["case"].to_numpy(), table["specimen"].to_numpy(), X, None, names)
