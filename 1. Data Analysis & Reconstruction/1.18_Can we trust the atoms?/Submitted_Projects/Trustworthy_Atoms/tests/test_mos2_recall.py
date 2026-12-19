import numpy as np
import pytest

from atoms_challenge.baseline import predict
from atoms_challenge.mos2_recall import convert_coordinates


def test_candidate_window_keeps_diagonal_peaks_outside_euclidean_limit():
    image = np.zeros((40, 40))
    image[12, 12] = 9
    image[16, 16] = 6
    image[13, 14] = 2
    assert len(predict(image, min_distance=5)["xy"]) == 1
    assert len(predict(image, min_distance=5, candidate_radius=3)["xy"]) == 2


def test_annotations_are_scaled_in_xy_order():
    np.testing.assert_array_equal(convert_coordinates([[6, 8, 0]], .01, .02), [[4, 3]])
    with pytest.raises(ValueError, match="Invalid annotation"):
        convert_coordinates([[6, 8, 0]], .01, 0)


def test_published_vector_marker_center_uses_panel_transform():
    from xml.etree.ElementTree import Element
    from atoms_challenge.mos2_figure import placed_center

    marker = Element("path", {"d": "M 3 2 L 5 2 L 5 4 L 3 4 Z",
                              "transform": "matrix(2, 0, 0, 3, 10, 20)"})
    np.testing.assert_array_equal(placed_center(marker), [18, 29])


def test_local_repair_needs_neighbors_on_multiple_sides():
    from atoms_challenge.mos2_recall import supported_additions

    angles = np.deg2rad([0, 120, 240])
    anchors = np.column_stack((np.cos(angles), np.sin(angles))) * 18
    candidates = np.array([[0, 0], [30, 0], [17, 0]])
    np.testing.assert_array_equal(supported_additions(anchors, candidates, .01), [[0, 0]])


def test_edge_repair_uses_scales_and_obtuse_neighbors():
    from atoms_challenge.mos2_recall import weak_peak_repair

    anchors = np.array([[75, 54], [90, 79], [50, 23], [64, 46]])
    candidates = np.array([[90, 62], [65, 36]])
    np.testing.assert_array_equal(
        weak_peak_repair(anchors, candidates, candidates[:1], (96, 96), .01187), [[90, 62]]
    )
    assert not len(weak_peak_repair(anchors, candidates, np.empty((0, 2)), (96, 96), .01187))


def test_quadratic_peak_recovers_off_pixel_maximum_and_keeps_flat_candidate():
    from atoms_challenge.mos2_recall import quadratic_peak

    y, x = np.indices((9, 9))
    surface = -2 * (x - 4.3)**2 - (y - 3.8)**2
    point = np.array([4., 4.])
    np.testing.assert_allclose(quadratic_peak(surface, point), [4.3, 3.8])
    np.testing.assert_array_equal(quadratic_peak(np.zeros((9, 9)), point), point)


def test_interior_screen_requires_both_contrast_and_balanced_neighbors():
    from atoms_challenge.mos2_recall import screen_interior_peaks

    y, x = np.indices((101, 101))
    point = np.array([50., 50.])
    anchors = point + 18 * np.array([[1., 0.], [-.5, .866], [-.5, -.866]])
    image = sum(np.exp(-((x - px)**2 + (y - py)**2) / 8) for px, py in anchors)
    assert not len(screen_interior_peaks(image, anchors, point[None], .01))
    image += np.exp(-((x - 50)**2 + (y - 50)**2) / 8)
    np.testing.assert_array_equal(screen_interior_peaks(image, anchors, point[None], .01), [point])
    anchors[0] += [8, 0]
    assert not len(screen_interior_peaks(image, anchors, point[None], .01))


def test_strict_screen_rejects_candidate_with_too_close_lattice_neighbor():
    from atoms_challenge.mos2_recall import screen_interior_peaks

    point = np.array([50., 50.])
    angles = np.deg2rad([0., 120., 240.])
    anchors = point + 14.8 * np.column_stack((np.cos(angles), np.sin(angles)))
    y, x = np.indices((101, 101))
    image = sum(np.exp(-((x - px)**2 + (y - py)**2) / 8) for px, py in np.vstack((anchors, point)))
    np.testing.assert_array_equal(screen_interior_peaks(image, anchors, point[None], .01), [point])
    assert not len(screen_interior_peaks(image, anchors, point[None], .01, strict=True))


def test_balanced_screen_retains_strict_peak_and_recovers_balanced_shell():
    from atoms_challenge.mos2_recall import screen_interior_peaks

    point = np.array([50., 50.])
    angles = np.deg2rad([0., 134., 247.])
    anchors = point + 18 * np.column_stack((np.cos(angles), np.sin(angles)))
    y, x = np.indices((101, 101))
    image = sum(np.exp(-((x - px)**2 + (y - py)**2) / 8) for px, py in np.vstack((anchors, point)))
    assert not len(screen_interior_peaks(image, anchors, point[None], .01, strict=True))
    np.testing.assert_array_equal(screen_interior_peaks(image, anchors, point[None], .01, balanced=True), [point])


def test_strong_contrast_recovers_close_peak_only_with_clear_signal():
    from atoms_challenge.mos2_recall import screen_interior_peaks

    point = np.array([50., 50.])
    angles = np.deg2rad([0., 120., 240.])
    anchors = point + 14.8 * np.column_stack((np.cos(angles), np.sin(angles)))
    y, x = np.indices((101, 101))
    background = sum(np.exp(-((x - px)**2 + (y - py)**2) / 8) for px, py in anchors)
    peak = np.exp(-((x - 50)**2 + (y - 50)**2) / 8)
    assert not len(screen_interior_peaks(background + peak, anchors, point[None], .01, balanced=True))
    assert not len(screen_interior_peaks(background + .4 * peak, anchors, point[None], .01, strong_contrast=True))
    np.testing.assert_array_equal(
        screen_interior_peaks(background + peak, anchors, point[None], .01, strong_contrast=True), [point]
    )


def test_compact_shell_recovers_weaker_peak_with_even_neighbor_spacing():
    from atoms_challenge.mos2_recall import screen_interior_peaks

    point = np.array([50., 50.])
    angles = np.deg2rad([0., 120., 240.])
    anchors = point + 14.8 * np.column_stack((np.cos(angles), np.sin(angles)))
    y, x = np.indices((101, 101))
    background = sum(np.exp(-((x - px)**2 + (y - py)**2) / 8) for px, py in anchors)
    peak = np.exp(-((x - 50)**2 + (y - 50)**2) / 8)
    image = background + .4 * peak
    assert not len(screen_interior_peaks(image, anchors, point[None], .01, strong_contrast=True))
    assert not len(screen_interior_peaks(background + .3 * peak, anchors, point[None], .01, compact_shell=True))
    np.testing.assert_array_equal(
        screen_interior_peaks(image, anchors, point[None], .01, compact_shell=True), [point]
    )


def test_isolated_peak_tolerates_weak_wide_contrast_at_fine_sampling():
    from atoms_challenge.mos2_recall import screen_interior_peaks

    point = np.array([50., 50.])
    angles = np.deg2rad([0., 134., 247.])
    anchors = point + 16.5 * np.column_stack((np.cos(angles), np.sin(angles)))
    y, x = np.indices((101, 101))
    background = sum(np.exp(-((x - px)**2 + (y - py)**2) / 8) for px, py in anchors)
    radius = np.hypot(x - 50, y - 50)
    image = background + .4 * np.exp(-radius**2 / 8) + .3 * np.exp(-(radius - 11.5)**2 / 2)
    assert not len(screen_interior_peaks(image, anchors, point[None], .01, compact_shell=True))
    np.testing.assert_array_equal(
        screen_interior_peaks(image, anchors, point[None], .01, isolated_peak=True), [point]
    )


def test_narrow_contrast_recovers_peak_between_slightly_uneven_neighbors():
    from atoms_challenge.mos2_recall import screen_interior_peaks

    point = np.array([50., 50.])
    angles = np.deg2rad([0., 134., 247.])
    anchors = point + 15.7 * np.column_stack((np.cos(angles), np.sin(angles)))
    y, x = np.indices((101, 101))
    background = sum(np.exp(-((x - px)**2 + (y - py)**2) / 8) for px, py in anchors)
    radius = np.hypot(x - 50, y - 50)
    surround = .35 * np.exp(-(radius - 11.5)**2 / 2)
    peak = np.exp(-radius**2 / 8)
    image = background + surround + .5 * peak
    assert not len(screen_interior_peaks(image, anchors, point[None], .01, isolated_peak=True))
    assert not len(screen_interior_peaks(background + surround + .3 * peak, anchors, point[None], .01, narrow_peak=True))
    np.testing.assert_array_equal(
        screen_interior_peaks(image, anchors, point[None], .01, narrow_peak=True), [point]
    )


def test_uniform_ring_recovers_round_peak_with_a_close_anchor():
    from atoms_challenge.mos2_recall import screen_interior_peaks

    point = np.array([50., 50.])
    angles = np.deg2rad([0., 134., 247.])
    radii = np.array([15., 17.3, 17.6])
    anchors = point + radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    y, x = np.indices((101, 101))
    background = sum(np.exp(-((x - px)**2 + (y - py)**2) / 8) for px, py in anchors)
    peak = np.exp(-((x - 50)**2 + (y - 50)**2) / 8)
    image = background + .4 * peak
    assert not len(screen_interior_peaks(image, anchors, point[None], .01, narrow_peak=True))
    assert not len(screen_interior_peaks(background, anchors, point[None], .01, uniform_ring=True))
    np.testing.assert_array_equal(
        screen_interior_peaks(image, anchors, point[None], .01, uniform_ring=True), [point]
    )


def test_run_enables_required_stages_for_uniform_ring_screen(tmp_path):
    import csv

    from atoms_challenge.mos2_recall import run

    run([("blank", np.zeros((24, 24)), np.empty((0, 2)), .015625)],
        tmp_path, uniform_ring_screen=True)
    with (tmp_path / "frames.csv").open() as stream:
        methods = {row["method"] for row in csv.DictReader(stream)}
    assert {"weak_repair", "isolated_repair", "uniform_ring_repair"} <= methods


def test_inner_ring_experiment_exports_both_candidate_modes(tmp_path):
    import csv

    from atoms_challenge.mos2_recall import run

    run([("blank", np.zeros((24, 24)), np.empty((0, 2)), .015625)],
        tmp_path, inner_ring_screen=True)
    with (tmp_path / "frames.csv").open() as stream:
        metrics = {row["method"]: row for row in csv.DictReader(stream)}
    assert metrics["uniform_ring_repair"]["fp"] == metrics["inner_ring_repair"]["fp"] == "0"


def test_outer_ring_screen_keeps_baseline_available(tmp_path):
    import csv

    from atoms_challenge.mos2_recall import run

    run([("blank", np.zeros((24, 24)), np.empty((0, 2)), .015625)],
        tmp_path, outer_ring_screen=True)
    with (tmp_path / "frames.csv").open() as stream:
        metrics = {row["method"]: row for row in csv.DictReader(stream)}
    assert metrics["inner_ring_repair"]["fp"] == metrics["outer_ring_repair"]["fp"] == "0"


def test_wide_ring_screen_retains_outer_ring_comparator(tmp_path):
    import csv

    from atoms_challenge.mos2_recall import run

    run([("blank", np.zeros((24, 24)), np.empty((0, 2)), .015625)],
        tmp_path, wide_ring_screen=True)
    with (tmp_path / "frames.csv").open() as stream:
        metrics = {row["method"]: row for row in csv.DictReader(stream)}
    assert metrics["outer_ring_repair"]["fp"] == metrics["wide_ring_repair"]["fp"] == "0"


def test_weak_outer_screen_keeps_wide_ring_comparator(tmp_path):
    import csv

    from atoms_challenge.mos2_recall import run

    run([("blank", np.zeros((24, 24)), np.empty((0, 2)), .015625)],
        tmp_path, weak_outer_screen=True)
    with (tmp_path / "frames.csv").open() as stream:
        metrics = {row["method"]: row for row in csv.DictReader(stream)}
    assert metrics["wide_ring_repair"]["fp"] == metrics["weak_outer_repair"]["fp"] == "0"


def test_tight_neighbor_screen_keeps_weak_outer_comparator(tmp_path):
    import csv

    from atoms_challenge.mos2_recall import run

    run([("blank", np.zeros((24, 24)), np.empty((0, 2)), .015625)],
        tmp_path, tight_neighbor_screen=True)
    with (tmp_path / "frames.csv").open() as stream:
        metrics = {row["method"]: row for row in csv.DictReader(stream)}
    assert metrics["weak_outer_repair"]["fp"] == metrics["tight_neighbor_repair"]["fp"] == "0"


def test_stage_losses_distinguishes_candidate_absence_and_assignment():
    from atoms_challenge.mos2_recall import stage_losses

    reference = np.array([[0, 0], [1, 0], [10, 0], [20, 0], [30, 0]])
    generated = np.array([[.4, 0], [10, 0], [20, 0]])
    pool = np.array([[.4, 0], [20, 0]])
    final = np.array([[.4, 0]])
    assert stage_losses(reference, generated, pool, final) == {
        "references": 5, "matched": 1, "no_generated_candidate": 1,
        "preselection_loss": 1, "final_screen_loss": 1, "assignment_collision": 1,
    }
