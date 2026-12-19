"""Module 1: data ingestion. One Case per series; originals are never modified (frames are read-only copies)."""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

READOUT_NM = 0.02  # stage readout error stated in the challenge README


@dataclass
class Case:
    case: str
    split: str
    specimen: str
    kV: float
    pixel_A: float
    interval_s: float
    dose_rate: float          # e/Å²/s, nominal (cases.csv)
    counts_per_px: float
    frames: np.ndarray        # (n, H, W) counts, read-only
    stage_nm: np.ndarray      # (n, 2) x, y; frame 0 = 0
    origin: str | None = None  # label, dev only
    truth: dict = field(default_factory=dict)  # synthetic twin only: artifact, onset, defocus...

    @property
    def n(self):
        return self.frames.shape[0]

    @property
    def stage_px(self):
        """Shift (dx, dy) in px that brings frame k onto frame 0 according to the stage log."""
        px = self.stage_nm.astype(np.float64) * 10.0 / self.pixel_A
        return px - px[0]

    @property
    def readout_px(self):
        return READOUT_NM * 10.0 / self.pixel_A

    @property
    def dose_at_frame(self):
        """Nominal dose received before frame k, relative to frame 0 (e/Å²). A rate x time product, not a
        measured per-area dose (TEM-view accumulates dose per session)."""
        return self.dose_rate * self.interval_s * np.arange(self.n)


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load_cases(root, splits=None, cases=None):
    """All series under `root` (organizers' layout: cases.csv, dev_labels.csv, series/*.npz)."""
    root = Path(root)
    labels = {}
    if (root / "dev_labels.csv").exists():
        labels = {r["case"]: r["origin"] for r in _read(root / "dev_labels.csv")}
    truth = {}
    if (root / "truth_details.csv").exists():
        truth = {r["case"]: r for r in _read(root / "truth_details.csv")}
    out = []
    for r in _read(root / "cases.csv"):
        if splits and r["split"] not in splits:
            continue
        if cases and r["case"] not in cases:
            continue
        d = np.load(root / r["file"])
        frames = d["frames"].astype(np.float64)
        frames.setflags(write=False)
        t = truth.get(r["case"], {})
        out.append(Case(case=r["case"], split=r["split"], specimen=r["specimen"], kV=float(r["kV"]),
                        pixel_A=float(r["pixel_A"]), interval_s=float(r["frame_interval_s"]),
                        dose_rate=float(r["dose_e_per_A2_per_s"]), counts_per_px=float(r["counts_per_px"]),
                        frames=frames, stage_nm=d["stage_nm"].astype(np.float64), origin=labels.get(r["case"]),
                        truth={k: t[k] for k in ("artifact", "onset_frame", "artifact_size", "defocus_nm",
                                                 "thickness_nm") if k in t}))
    return out
