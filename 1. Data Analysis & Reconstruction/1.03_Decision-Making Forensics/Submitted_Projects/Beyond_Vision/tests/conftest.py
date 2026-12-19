"""Fixtures for protocol tests. Protected-label behaviour is tested on MOCK data only:
fabricated traces in a temporary directory, never the real gpt2 or LOCKED labels."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from dmf import io, protocol, transfer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

MOCK_FEATURES = ["mean", "std"]
RAW_DATA = io.project_root() / "data"          # the organisers' files; not distributed with the repository


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_raw_data: the test reads the organisers' files in data/ (label-free or DEV only)")


def pytest_collection_modifyitems(config, items):
    """Without data/ (a distributed copy), skip the tests that read the organisers' files instead of failing them."""
    if any(RAW_DATA.glob("*.pkl")):
        return
    skip = pytest.mark.skip(reason="needs the organisers' raw data in data/, which is not distributed")
    for item in items:
        if item.get_closest_marker("needs_raw_data") or "dev_x" in getattr(item, "fixturenames", ()):
            item.add_marker(skip)


def mock_trace(seed: int, selection=None) -> dict:
    rng = np.random.default_rng(seed)
    return {t: {"patches": rng.random((io.N_CAND, io.PATCH, io.PATCH)).astype(np.float32),
                "selected_candidate": (t * 7 + seed) % io.N_CAND if selection is None else selection,
                "selected_patch": np.zeros((io.PATCH, io.PATCH), np.float32), "position": (0, 0)}
            for t in range(io.N_STEPS)}


def mock_record(root: Path, schema: str, **changes) -> dict:
    """A structurally valid freeze record for the mock project in ``root`` (unsealed)."""
    cols = transfer.columns("raw", MOCK_FEATURES)
    model = {"mode": "independent", "representation": "raw", "lam": 1.0, "columns": cols,
             "mean": [0.0, 0.0], "scale": [1.0, 1.0], "coef": [0.5, -0.5]}
    record = {
        "schema": schema, "status": protocol.FROZEN, "created": "2026-01-01T00:00:00+01:00",
        "authorisation": {"decision": "D-000 (mock)", "by": "test suite"},
        "feature_names": MOCK_FEATURES, "models": {"gpt0/raw": model, "gpt0/selected": {"pointer": "gpt0/raw"}},
        "roles": {"transfer_primary": {"gpt0": "gpt0/selected"}},
        "config": json.loads((root / "configs/mock.json").read_text()),
        "config_sha256": protocol.hash_files(root, ["configs/mock.json"]),
        "code_sha256": protocol.hash_files(root, ["src/mock_code.py"]),
        "protocol_sha256": protocol.hash_files(root, ["docs/MOCK_PROTOCOL.md"]),
        "data_sha256": protocol.data_hashes(root / "data"),
    }
    record.update(changes)
    return record


def write_record(root: Path, kind: str, record: dict, sealed: bool = True) -> None:
    rel = {"gpt01": protocol.GPT01_FREEZE_FILE, "final": protocol.FINAL_FREEZE_FILE}[kind]
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(json.dumps(protocol.seal(record) if sealed else record))


@pytest.fixture
def mock_project(tmp_path):
    """A throw-away project root with fabricated gpt0 / gpt2 traces and no freeze record."""
    for rel, text in {"configs/mock.json": '{"seed": 1}', "src/mock_code.py": "x = 1\n",
                      "docs/MOCK_PROTOCOL.md": "mock protocol\n"}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    (tmp_path / "data").mkdir()
    for name, seed in (("gpt0", 1), ("gpt2", 2)):
        with open(io.trace_path(name, tmp_path / "data"), "wb") as fh:
            pickle.dump(mock_trace(seed), fh)
    return tmp_path
