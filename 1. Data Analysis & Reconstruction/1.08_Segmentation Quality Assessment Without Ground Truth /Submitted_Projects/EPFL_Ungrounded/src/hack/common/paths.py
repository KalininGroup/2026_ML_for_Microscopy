"""Where the data and the results live.

Every path in the project goes through this module. Set DATA_DIR to point at the data
(for example on a remote machine or a mounted drive); it defaults to ./data in the repo.
Set HACK_USER to max or sam so results land in results/<user>/.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")).expanduser()
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).expanduser()
HACK_USER = os.environ.get("HACK_USER", "shared")

# One folder per dataset, as created by scripts/download_data.py
S1_FIBSEM = DATA_DIR / "s1_fibsem"
S1_CRYOET = DATA_DIR / "s1_cryoet"
S1_PLACENTA = DATA_DIR / "s1_placenta"


def _root_containing(base: Path, marker: str) -> Path:
    """Return `base`, or the folder below it that holds `marker`.

    Zips sometimes unpack into an extra top-level folder; this hides that difference.
    """
    if (base / marker).exists():
        return base
    hits = sorted(p.parent for p in base.rglob(marker) if "__MACOSX" not in p.parts)
    if not hits:
        raise FileNotFoundError(f"no '{marker}' under {base}. Did you download and unzip it?")
    return min(hits, key=lambda p: len(p.parts))


def cryoet_root() -> Path:
    """Folder holding image/, segmentations/ and sample_groundtruth/."""
    return _root_containing(S1_CRYOET, "segmentations")


def placenta_root() -> Path:
    """Folder holding image/ and segmentations/ for the placenta sCT volumes."""
    return _root_containing(S1_PLACENTA, "segmentations")


def fibsem_root() -> Path:
    """Folder holding data.csv and labels.csv (and key.csv, which a held-out test set does not have)."""
    return _root_containing(S1_FIBSEM, "data.csv")


@functools.cache
def _fibsem_csv_base() -> Path:
    # The CSV paths start with "data/hackathon/", but the zip adds a level: the files sit in
    # <fibsem_root>/data/data/hackathon/. Find the real "hackathon" folder and go up two levels.
    hits = [p for p in fibsem_root().rglob("hackathon") if p.is_dir() and "__MACOSX" not in p.parts]
    if not hits:
        raise FileNotFoundError(f"no 'hackathon' folder under {fibsem_root()}. Did you unzip data.zip?")
    return min(hits, key=lambda p: len(p.parts)).parent.parent


def fibsem_path(rel: str | Path) -> Path:
    """Resolve a relative path from data.csv or labels.csv, e.g. 'data/hackathon/batch_01/.../img_0001.tif'."""
    return _fibsem_csv_base() / rel


def results(*parts: str, user: str | None = None) -> Path:
    """Path inside results/<user>/; parent folders are created."""
    p = RESULTS_DIR / (user or HACK_USER) / Path(*parts) if parts else RESULTS_DIR / (user or HACK_USER)
    (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)
    return p
