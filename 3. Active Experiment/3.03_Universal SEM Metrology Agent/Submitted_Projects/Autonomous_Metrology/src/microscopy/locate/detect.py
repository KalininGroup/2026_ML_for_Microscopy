"""Candidate detection in one frame. BASELINE: blocks with the most edge structure.

Owner: replace with a real detector for each TargetSpec (template / features / learned model / Claude vision).
`find_candidates` is also an agent tool: keep the signature.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from microscopy.challenges import TargetSpec
from microscopy.imaging import bin_image, denoise, normalize, stage_for_pixel


@dataclass
class Candidate:
    u: float  # pixel column in the 1024 x 768 frame
    v: float  # pixel row
    stage_x: float  # stage position that centres this candidate [m]
    stage_y: float
    score: float  # higher = more likely the target (baseline: edge density, NOT a probability)
    label: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def structure_map(img: np.ndarray, bin_k: int = 8, block: int = 6) -> np.ndarray:
    """Edge energy averaged over blocks (binned coordinates)."""
    a = denoise(normalize(bin_image(img, bin_k)), 1.0)
    g = ndimage.gaussian_gradient_magnitude(a, 1.0)
    return ndimage.uniform_filter(g, block)


def find_candidates(img: np.ndarray, ro: dict, spec: TargetSpec | None = None, k: int = 5,
                    bin_k: int = 8) -> list[Candidate]:
    """Top-k structured spots in the frame, as stage positions (needs srot = rot = 0, see imaging.geometry)."""
    m = structure_map(img, bin_k)
    peaks = (m == ndimage.maximum_filter(m, size=9)) & (m > np.percentile(m, 90))
    rows, cols = np.nonzero(peaks)
    order = np.argsort(m[rows, cols])[::-1][:k]
    out = []
    for i in order:
        u, v = (cols[i] + 0.5) * bin_k - 0.5, (rows[i] + 0.5) * bin_k - 0.5
        x, y = stage_for_pixel(u, v, ro)
        out.append(Candidate(float(u), float(v), float(x), float(y), float(m[rows[i], cols[i]]), "structure"))
    return out
