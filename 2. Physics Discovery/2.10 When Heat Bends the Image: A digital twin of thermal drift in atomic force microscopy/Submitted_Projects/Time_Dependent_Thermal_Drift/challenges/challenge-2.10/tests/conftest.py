"""Shared fixtures for the Challenge 2.10 test-suite."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal_drift.io_utils import load_json  # noqa: E402
from thermal_drift.thermal import Programme  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def model_cfg() -> dict:
    return load_json(ROOT / "configs" / "model.json")


@pytest.fixture(scope="session")
def nominal_cfg() -> dict:
    return load_json(ROOT / "configs" / "programmes" / "nominal.json")


@pytest.fixture(scope="session")
def heldout_cfg() -> dict:
    return load_json(ROOT / "configs" / "programmes" / "heldout.json")


@pytest.fixture(scope="session")
def nominal_programme(nominal_cfg) -> Programme:
    return Programme.from_config(nominal_cfg)


@pytest.fixture(scope="session")
def heldout_programme(heldout_cfg) -> Programme:
    return Programme.from_config(heldout_cfg)


@pytest.fixture(scope="session")
def scan_cfg_full() -> dict:
    return load_json(ROOT / "configs" / "scan.json")


@pytest.fixture(scope="session")
def scan_cfg_light(scan_cfg_full) -> dict:
    """Smaller 128x128 scan sharing the full config's timing/surface semantics."""
    cfg = copy.deepcopy(scan_cfg_full)
    cfg["name"] = "test_scan_128"
    cfg["grid"]["nx"] = 128
    cfg["grid"]["ny"] = 128
    cfg["surface"]["extended_nx"] = 320
    cfg["surface"]["extended_ny"] = 320
    return cfg


@pytest.fixture()
def model_cfg_copy(model_cfg) -> dict:
    return copy.deepcopy(model_cfg)


@pytest.fixture()
def nominal_cfg_copy(nominal_cfg) -> dict:
    return copy.deepcopy(nominal_cfg)


@pytest.fixture(scope="session")
def sweeps_cfg() -> dict:
    return load_json(ROOT / "configs" / "sweeps.json")
