"""Run configuration: YAML file -> frozen dataclass. Every output records the resolved config."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

CONFIG_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"


def parse_seeds(spec: str) -> list[int]:
    """``"1-3,7"`` -> ``[1, 2, 3, 7]`` (the format of the kit's ``evaluate.py --seeds``)."""
    out: list[int] = []
    for part in spec.split(","):
        first, _, last = part.strip().partition("-")
        out += list(range(int(first), int(last) + 1)) if last else [int(first)]
    return out


@dataclass(frozen=True)
class Config:
    config_version: int = CONFIG_VERSION
    temview_root: str = "external/TEM-view"
    kit_root: str = "external/TEM-view-hackathon-2026"
    kv: float = 200.0
    wavelength_pm: float = 2.5079
    score_cone_mrad: float = 30.0
    dev_seeds: str = "1-10"
    holdout_seeds: str = "1001-1050"

    def __post_init__(self) -> None:
        if self.config_version != CONFIG_VERSION:
            raise ValueError(f"config_version {self.config_version} != {CONFIG_VERSION}")
        if self.wavelength_pm <= 0 or self.score_cone_mrad <= 0:
            raise ValueError("wavelength and score cone must be positive")
        if set(parse_seeds(self.dev_seeds)) & set(parse_seeds(self.holdout_seeds)):
            raise ValueError("development and hold-out seeds overlap")

    def path(self, name: str) -> Path:
        """Resolve ``temview_root`` or ``kit_root`` against the repo root."""
        value = Path(getattr(self, name))
        return value if value.is_absolute() else REPO_ROOT / value

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load(path: Path | None = None) -> Config:
    """Load a config file; unknown keys are an error, missing keys take the defaults."""
    raw = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text()) or {}
    unknown = set(raw) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**raw)
