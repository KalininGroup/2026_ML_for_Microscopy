"""What an image file says about its own scale and voltage."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Calibration:
    voltage_kv: float | None = None
    inv_nm_per_px: float | None = None
    beam_center: tuple[float, float] | None = None
    beam_center_source: str = ""       # "detected", "user"
    camera_length_m: float | None = None
    material: str = ""
    source: str = ""
