"""Test that only short pieces are removed."""

import numpy as np

from clean import remove_specks


def test_speck_is_removed_and_gap_is_kept():
    membrane = np.zeros((100, 200), dtype=bool)
    membrane[46:54, 10:90] = True  # two 800 nm pieces, 200 nm apart
    membrane[46:54, 110:190] = True
    with_speck = membrane.copy()
    with_speck[10:15, 10:15] = True
    assert (remove_specks(with_speck, pixel_size_nm=10.0) == membrane).all()
