"""Data access for challenge 05 (the kit is imported, never modified)."""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "external" / "TEM-view-hackathon-2026"
CHALLENGE = KIT / "challenges" / "05-sample-instrument-beam"
DATA = CHALLENGE / "data"
TEMVIEW = ROOT / "external" / "TEM-view"
ORIGINS = ("sample", "instrument", "beam")
CONTESTED = ("gr", "bio")


def kit_module(name: str):
    """Import baseline.py / score_origin.py from the kit without copying them."""
    if str(CHALLENGE) not in sys.path:
        sys.path.insert(0, str(CHALLENGE))
    return __import__(name)


@dataclass
class Case:
    case: str
    split: str
    specimen: str
    kV: float
    pixel_A: float
    frame_interval_s: float
    dose_rate: float  # e-/A^2/s
    counts_per_px: float
    file: str
    label: str | None = None

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        d = np.load(DATA / self.file)
        return d["frames"].astype(np.float64), d["stage_nm"].astype(np.float64)

    @property
    def meta(self) -> dict:
        return dict(case=self.case, specimen=self.specimen, kV=self.kV, pixel_A=self.pixel_A,
                    frame_interval_s=self.frame_interval_s, dose_rate=self.dose_rate,
                    counts_per_px=self.counts_per_px)


@lru_cache(maxsize=1)
def load_cases() -> tuple[Case, ...]:
    with open(DATA / "cases.csv") as f:
        rows = list(csv.DictReader(f))
    with open(DATA / "dev_labels.csv") as f:
        labels = {r["case"]: r["origin"] for r in csv.DictReader(f)}
    out = []
    for r in rows:
        out.append(Case(case=r["case"], split=r["split"], specimen=r["specimen"], kV=float(r["kV"]),
                        pixel_A=float(r["pixel_A"]), frame_interval_s=float(r["frame_interval_s"]),
                        dose_rate=float(r["dose_e_per_A2_per_s"]), counts_per_px=float(r["counts_per_px"]),
                        file=r["file"], label=labels.get(r["case"])))
    return tuple(out)


def dev_cases() -> list[Case]:
    return [c for c in load_cases() if c.split == "dev"]


def test_cases() -> list[Case]:
    return [c for c in load_cases() if c.split == "test"]
