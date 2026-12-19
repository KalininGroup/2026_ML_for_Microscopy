"""3-fold position-level cross-fitting for the real HZO / HfO2 / ZrO2 fields (Phase 4; protocol: evaluation_splits.yaml position_cv3).

Fold k holds out Position k of ALL materials (3 fields); the other two positions of all materials (6 fields) are the development set.
A "field" is (material, position): both scan directions, every channel, both modalities, every patch and every derived version of that
field belong to it. Parameter choice, training and any tuning may only touch `development` fields of the fold being scored.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "configs" / "label_free" / "evaluation_splits.yaml"
MATERIALS = ("HZO", "HfO2", "ZrO2")
POSITIONS = ("Position 1", "Position 2", "Position 3")


@dataclass(frozen=True)
class Fold:
    index: int
    held_out_positions: tuple[str, ...]
    development_positions: tuple[str, ...]

    @property
    def held_out(self) -> list[tuple[str, str]]:
        return [(m, p) for m in MATERIALS for p in self.held_out_positions]

    @property
    def development(self) -> list[tuple[str, str]]:
        return [(m, p) for m in MATERIALS for p in self.development_positions]


def folds(path: Path = SPLITS) -> list[Fold]:
    cfg = yaml.safe_load(Path(path).read_text())["real_data_split"]["position_cv3"]["folds"]
    out = []
    for i, f in enumerate(cfg, 1):
        held = tuple(f["held_out"])
        out.append(Fold(i, held, tuple(p for p in POSITIONS if p not in held)))
    return out


def field_of(path) -> tuple[str, str]:
    """(material, position) of a data path laid out as .../<material>/<Position k>/<modality>/<file>."""
    parts = Path(path).parts
    for i, p in enumerate(parts):
        if p.startswith("Position ") and i > 0 and parts[i - 1] in MATERIALS:
            return parts[i - 1], p
    raise ValueError(f"cannot determine field of {path}")


class LeakageError(RuntimeError):
    pass


def assert_no_leakage(fold: Fold, tuning_paths) -> None:
    """Raise if any path used for tuning/training/parameter choice belongs to a held-out field of this fold."""
    held = set(fold.held_out)
    bad = [str(p) for p in tuning_paths if field_of(p) in held]
    if bad:
        raise LeakageError(f"fold {fold.index}: {len(bad)} held-out file(s) used for tuning, e.g. {bad[0]}")


def development_paths(fold: Fold, paths):
    """Filter any iterable of data paths down to the fold's development fields."""
    dev = set(fold.development)
    return [p for p in paths if field_of(p) in dev]
