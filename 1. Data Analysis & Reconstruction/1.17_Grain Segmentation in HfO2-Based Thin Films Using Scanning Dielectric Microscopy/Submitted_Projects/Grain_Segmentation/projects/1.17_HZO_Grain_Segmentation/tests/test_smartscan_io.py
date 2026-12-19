import struct

import numpy as np
import tifffile as tf

from src.smartscan_io import read_smartscan


def _write(path, raw, gain, unit="um", channel="Z Height", size=(4, 3)):
    h = size[1], size[0]  # height, width
    header = bytearray(580)
    header[4:4 + 2 * len(channel)] = channel.encode("utf-16-le")
    struct.pack_into("<ii", header, 100, size[0], size[1])
    struct.pack_into("<dd", header, 140, 0.5, 0.5)
    struct.pack_into("<d", header, 220, gain)
    header[244:244 + 2 * len(unit)] = unit.encode("utf-16-le")
    preview = np.zeros(h, dtype=np.uint8)
    tf.imwrite(path, preview, extratags=[(50434, "B", raw.nbytes, raw.tobytes(), True), (50435, "B", len(header), bytes(header), True)])


def test_values_are_gain_scaled_and_flipped(tmp_path):
    raw = np.arange(12, dtype="<f4").reshape(3, 4)
    p = tmp_path / "scan.tiff"
    _write(p, raw, gain=-2.0)
    s = read_smartscan(p)
    assert s.channel == "Z Height" and s.unit == "um" and s.gain == -2.0
    assert s.scan_size_x == 0.5 and s.values.shape == (3, 4)
    assert np.array_equal(s.values, np.flipud(raw.astype(float) * -2.0))


def test_wrong_sample_count_is_rejected(tmp_path):
    import pytest

    raw = np.arange(5, dtype="<f4")
    p = tmp_path / "bad.tiff"
    _write(p, raw, gain=1.0)
    with pytest.raises(ValueError):
        read_smartscan(p)
