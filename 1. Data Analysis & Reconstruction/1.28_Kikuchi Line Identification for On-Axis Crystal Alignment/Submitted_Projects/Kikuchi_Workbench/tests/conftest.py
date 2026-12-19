"""Shared fixtures. The tests read the known frames of the project only, never the validation folder.

Tests that need files outside this folder (the data, the original programs) are skipped when those
are missing, so the suite also runs on a copy of the folder alone.
"""

import csv
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
WORKBENCH = HERE.parent
PROJECT = WORKBENCH.parent
DATA = PROJECT / "Hackathon Files" / "Hackathon Files"
sys.path[:0] = [str(WORKBENCH), str(HERE)]

from workbench import analysis, decode  # noqa: E402

BLOCKED = ("22.42.59", "23.02.05", "23.29.09")  # start of the names; the HAADF detector was inserted


def flucam_files() -> list[Path]:
    """EMI files of the known FluCam frames (top level of the data folder only)."""
    return sorted(DATA.glob("*FluCam*.emi"))


def frame_file(time: str) -> Path:
    found = next((p for p in flucam_files() if p.name.startswith(time)), None)
    if found is None:
        pytest.skip("the project data are not here")
    return found


def load(path: Path) -> analysis.Pattern:
    return analysis.Pattern(path.name, decode.decode(path.name, path.read_bytes()))


def _detect(path: Path):
    pattern = load(path)
    digest = hashlib.md5(pattern.counts.astype("<i4").tobytes()).hexdigest()
    return path.name, dict(found=analysis.detect(pattern), centre=pattern.centre, cross=analysis.crosscheck(pattern), md5=digest)


@pytest.fixture(scope="session")
def detections():
    """Analysis and cross-check of every known FluCam frame, {file name: result}. Takes a few minutes."""
    files = flucam_files()
    if not files:
        pytest.skip("the project data are not here")
    with ProcessPoolExecutor(2) as pool:
        return dict(pool.map(_detect, files))


@pytest.fixture(scope="session")
def example():
    """The example pattern that comes with the program, analysed."""
    pattern = load(WORKBENCH / "examples" / "FluCam CCD -518 +329.tif")
    return pattern, analysis.detect(pattern)


@pytest.fixture(scope="session")
def correction_table():
    """Rows of results/report/tables/tilt_corrections.csv of the project: one per distinct known frame."""
    path = PROJECT / "results" / "report" / "tables" / "tilt_corrections.csv"
    if not path.exists():
        pytest.skip("the project results are not here")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
