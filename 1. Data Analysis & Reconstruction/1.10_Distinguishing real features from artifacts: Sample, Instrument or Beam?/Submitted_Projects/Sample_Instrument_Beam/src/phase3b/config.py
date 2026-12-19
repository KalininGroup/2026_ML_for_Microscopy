"""Shared paths, constants and configuration loading for Phase 3B."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_CHALLENGE = ROOT / "official" / "challenges" / "05-sample-instrument-beam"
DATA = OFFICIAL_CHALLENGE / "data"
CASES_CSV = DATA / "cases.csv"
DEV_LABELS_CSV = DATA / "dev_labels.csv"

PHASE2_FEATURES_CSV = ROOT / "results" / "phase2" / "features_v2_all_cases.csv"
PHASE3A_DEV_EXCHANGE_CSV = ROOT / "results" / "phase3a2" / "development_features_phase3a2.csv"
FROZEN_SCHEMA_JSON = ROOT / "results" / "phase3a3" / "frozen_feature_schema.json"

RESULTS = ROOT / "results" / "phase3b"
FEATURES_DIR = RESULTS / "features"
FIGURES_DIR = RESULTS / "figures"
SUBMISSION_DIR = ROOT / "submission"
CONFIG_DIR = ROOT / "configs"

ORIGINS = ("sample", "instrument", "beam")
CONTESTED_SPECIMENS = ("gr", "bio")
SPECIMENS = ("au", "bio", "gr", "mof", "si", "sto")

# Class-admissibility prior stated verbatim in the official challenge README:
# "UiO-66 (mof) only occurs as beam, and Au, Si and SrTiO3 never do: in those
# cases knowing your materials is fair."  This is task documentation, not a
# quantity estimated from development labels.
ADMISSIBLE_ORIGINS = {
    "mof": ("beam",),
    "au": ("sample", "instrument"),
    "si": ("sample", "instrument"),
    "sto": ("sample", "instrument"),
    "gr": ORIGINS,
    "bio": ORIGINS,
}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML experiment configuration (defaults to configs/phase3b.yaml)."""
    path = Path(path) if path else CONFIG_DIR / "phase3b.yaml"
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
