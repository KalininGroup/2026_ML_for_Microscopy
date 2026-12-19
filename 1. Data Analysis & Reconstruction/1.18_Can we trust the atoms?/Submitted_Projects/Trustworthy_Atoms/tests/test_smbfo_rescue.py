import json
from pathlib import Path

import numpy as np
import pytest

from atoms_challenge import smbfo_rescue

POLICY = json.loads((Path(__file__).parents[1] / "results/confidence-v5-rescue.json").read_text())


def test_rectangular_image_uses_correct_interior():
    points = [[4, 4], [195, 95], [196, 95], [195, 96]]
    np.testing.assert_array_equal(smbfo_rescue.interior(points, (100, 200)), points[:2])


@pytest.mark.parametrize("clustered,accepted", [(False, True), (True, False)])
def test_rescue_keeps_occupancy_and_checks_near_duplicate_peaks(monkeypatch, clustered, accepted):
    # A 2 by 2 nm interior expects 50 columns at the fixed 0.4 nm repeat.
    points = np.array([(x, y) for x in range(10, 100, 10) for y in range(10, 65, 10)],
                      dtype=float)[:50]
    if clustered:
        points[1] = points[0] + [1, 0]

    def detect(image, pixel_nm, settings):
        return points[:25] if settings == POLICY["base_detector"] else points

    monkeypatch.setattr(smbfo_rescue, "detector", detect)
    _, _, old, new, _, ratio, _, rescued = smbfo_rescue.evaluate_crop(
        np.zeros((108, 108)), .02, POLICY
    )
    assert rescued and old == pytest.approx(.5) and ratio == pytest.approx(1)
    assert (new >= POLICY["minimum_occupancy"]) == accepted


def test_base_spatial_veto_and_rescue_behavior():
    policy = {**POLICY, "maximum_base_close_fraction": .05}
    assert smbfo_rescue.spatial_score(.95, .051, False, policy) == 0
    assert smbfo_rescue.spatial_score(.95, .05, False, policy) == .95
    assert smbfo_rescue.spatial_score(0, .03, True, policy) == 0
    assert smbfo_rescue.spatial_score(.95, .051, False, POLICY) == .95


def test_near_neighbors_use_physical_distance_and_flag_both_members():
    points = [[0, 0], [3, 0], [20, 0]]
    np.testing.assert_array_equal(smbfo_rescue.close_neighbors(points, .05, .19), [True, True, False])
    assert smbfo_rescue.close_fraction(points, .1, .19) == 0.


def test_nonfinite_input_is_reported_and_abstained(tmp_path):
    import csv

    image = np.zeros((12, 12))
    image[2, 1] = np.nan
    policy = {**POLICY, "maximum_base_close_fraction": .05}
    smbfo_rescue.run([("damaged", "field", image, [[4, 4]], .02)], policy, tmp_path)
    with (tmp_path / "frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["method"] for row in rows} == {"v4", "v5", "v6"}
    assert all(int(row["nonfinite_pixels"]) == 1 and float(row["score"]) == 0 for row in rows)


def test_local_occupancy_flags_sparse_region_at_equal_global_count():
    points = np.array([(29, 29), (79, 29), (29, 79), (79, 79)])
    shape = (108, 108)
    lattice_nm = .4
    scale = np.sqrt(.5) * lattice_nm / 50
    assert smbfo_rescue.minimum_local_occupancy(points, shape, scale, lattice_nm, 2) == pytest.approx(1)
    points[0] = [78, 28]
    assert smbfo_rescue.minimum_local_occupancy(points, shape, scale, lattice_nm, 2) == 0.
