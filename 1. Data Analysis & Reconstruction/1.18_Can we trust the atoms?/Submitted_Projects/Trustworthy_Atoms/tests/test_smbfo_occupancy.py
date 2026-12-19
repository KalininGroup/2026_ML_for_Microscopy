import numpy as np
import pytest

from atoms_challenge.smbfo_occupancy import acceptance_score, occupancy


def test_density_uses_only_interior_and_physical_area():
    points = [[4, 4], [251, 251], [252, 251], [0, 100]]
    scale = .4 / 248
    assert occupancy(points, scale, .4) == pytest.approx(1)
    assert occupancy(points, 2 * scale, .4) == pytest.approx(.25)


def test_empty_or_overcrowded_crop_abstains():
    assert occupancy(np.empty((0, 2)), .015625, .4) == 0
    assert acceptance_score(1.151, 1.15) == 0
    assert acceptance_score(1.15, 1.15) == 1.15
    with pytest.raises(ValueError, match="Physical"):
        occupancy([], float("nan"), .4)
