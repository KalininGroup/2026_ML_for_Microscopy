import struct
from pathlib import Path

import numpy as np
import tifffile
from extended.headers import inspect_file
from src.segmentation.threshold_methods import _cleanup


def test_private_header(tmp_path: Path):
    h = bytearray(352)
    struct.pack_into("<II", h, 100, 4, 4)
    struct.pack_into("<dd", h, 140, 2, 3)
    struct.pack_into("<I", h, 348, 2)
    im = np.arange(16, dtype=np.uint8).reshape((4, 4))
    raw = im[::-1].astype("<f4").tobytes()
    dst = tmp_path / "mock.tiff"
    tifffile.imwrite(
        dst,
        im,
        datetime="2000:01:01 00:00:00",
        extratags=[
            (50432, "I", 1, 0x0E031301, False),
            (50433, "I", 1, 0x01000002, False),
            (50434, "B", len(raw), raw, False),
            (50435, "B", len(h), bytes(h), False),
        ],
    )
    row = inspect_file(dst)
    assert row["x_um"] == 2 and row["y_um"] == 3 and row["r_flip"] == 1


def test_closing_alone_erases_outer_ring():
    mask = np.ones((9, 9), dtype=bool)
    for opening in [0, 1]:
        kw = dict(opening_radius=opening, min_area=0, fill_holes=False)
        control = _cleanup(mask, closing_radius=0, **kw)
        assert control[0, 4]
        actual = _cleanup(mask, closing_radius=1, **kw)
        assert actual[1:-1, 1:-1].all() and actual.sum() == 49
