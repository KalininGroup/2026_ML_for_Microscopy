"""Common test configuration: the --data option and the fixture that locates the data."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def pytest_addoption(parser):
    parser.addoption("--data", default=None, help="data folder; default: Datasets/ at the project root")


@pytest.fixture(scope="session")
def data(request) -> Path:
    """The --data folder, otherwise <root>/Datasets; skips the test if the folder is missing."""
    folder = Path(request.config.getoption("--data") or ROOT / "Datasets")
    if not folder.is_dir():
        pytest.skip(f"missing data folder: {folder}")
    return folder
