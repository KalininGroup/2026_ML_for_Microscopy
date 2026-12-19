"""Small file contracts shared by the independent HCCI challenge stages."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

PAPER = Path(__file__).resolve().parents[1]
STARTER = PAPER / "vendor/starter"
DATA = PAPER / "study/data"
SAMPLES = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
FOLDS = ("01", "02", "12", "0", "1", "2")


def sha(p: Path) -> str:
    """Hash a local artifact in bounded memory."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_files(folder: Path, outputs: dict[str, str], names: set[str]) -> None:
    """Check that the data used in a calculation still match the recorded run."""
    for name in sorted(names):
        if not (folder / name).is_file() or outputs.get(name) != sha(folder / name):
            raise ValueError(f"Missing or changed run data: {name}")


def read_csv(p: Path) -> list[dict[str, str]]:
    """Read an entire small table including files from Windows."""
    with p.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_json(p: Path) -> Any:
    """Read one UTF-8 record."""
    return json.loads(p.read_text(encoding="utf-8"))


def dump(p: Path, data: Any) -> None:
    """Save a JSON record atomically without nonstandard numeric values."""
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes((json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n").encode())
    tmp.replace(p)


def table(p: Path, rows: list[dict[str, Any]]) -> None:
    """Write a table, rejecting silent omissions or duplicate headers."""
    if not rows or any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError(f"Missing/inconsistent rows in {p}")
    with p.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def require(ok: object, why: str) -> None:
    """Raise an error even in optimised Python when the contract is violated."""
    if not ok:
        raise ValueError(why)


def samples(fold: str) -> set[str]:
    """Decode the set of specimens available to a fit."""
    require(fold in FOLDS, f"Unknown training set: {fold}")
    return {SAMPLES[int(i)] for i in fold}


def training_rows(inventory: list[dict[str, str]], fold: str, pool: str) -> list[dict[str, str]]:
    """Select a complete training set without observing outcomes."""
    allowed = samples(fold)
    require(pool in ("compact", "expanded"), "Unknown pool")
    chosen = [
        r
        for r in inventory
        if r["sample"] in allowed and (pool == "expanded" or int(r["compact"]) == 1)
    ]
    expected = (
        16 * len(allowed) if pool == "compact" else sum([260, 258, 256][int(i)] for i in fold)
    )
    require(
        len(chosen) == expected and len({r["image_id"] for r in chosen}) == expected,
        f"Incomplete {pool} training set {fold}",
    )
    require(len({r["stack"] for r in chosen}) == 4 * len(allowed), "Field count")
    return chosen
