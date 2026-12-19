import numpy as np
import pytest

from atoms_challenge.smbfo_transfer import central, crop_origins, unique_columns


def test_repeated_unit_cell_corners_become_one_reference_column():
    coords = np.array([[10., 20., 10.], [2., 3., 2.]])
    np.testing.assert_array_equal(unique_columns([7, 8, 7], coords), [[10., 2.], [20., 3.]])
    coords[1, 2] += 1
    with pytest.raises(ValueError, match="conflicting"):
        unique_columns([7, 8, 7], coords)


def test_crop_origins_are_fixed_and_both_point_sets_use_same_border():
    xy = np.array([[200, 200], [1800, 1800]])
    origins = list(crop_origins((2000, 2000), xy))
    assert len({origin for _, origin in origins}) == 4
    np.testing.assert_array_equal(
        central([[3, 10], [4, 4], [251, 251], [252, 10]]), [[4, 4], [251, 251]]
    )
