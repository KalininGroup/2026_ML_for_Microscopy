"""Every committed geometry file can be painted, and holds the same classes on every seed."""

import json
from pathlib import Path

import numpy as np
import pytest

from microscopy.segment.geometry import COLORS, paint

SEEDS = (1, 2, 3, 4, 6, 7)


@pytest.mark.parametrize("specimen", ["soimems", "asic", "photonic", "metalens"])
def test_geometry_files(specimen):
    geos = [json.loads(Path(f"segmentation/geometry/{specimen}-{s}.json").read_text()) for s in SEEDS]
    x, y = np.meshgrid(np.arange(-600, 600, 1.0), np.arange(-500, 500, 1.0))
    for seed, geo in zip(SEEDS, geos, strict=True):
        assert geo["classes"] == geos[0]["classes"] and geo["seed"] == seed and geo["specimen"] == specimen
        assert len(geo["classes"]) <= len(COLORS)
        assert set(np.unique(paint(geo, x, y, hv=15000))) == set(geo["classes"].values())
