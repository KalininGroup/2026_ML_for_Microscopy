import numpy as np

from atoms_challenge.structure_audit import spacing_errors


def test_spacing_metric_ignores_rigid_translation_but_detects_distortion():
    truth = np.array([[0., 0.], [3., 0.], [7., 0.]])
    rigid = truth + [0.4, 0.1]
    distorted = truth.copy()
    distorted[1, 0] += 0.6
    errors, total = spacing_errors(rigid, distorted, truth)
    assert total == 2
    np.testing.assert_allclose(errors[:, 0], [0, 0], atol=1e-12)
    np.testing.assert_allclose(errors[:, 1], [0.6, 0.6])


def test_missing_column_keeps_edges_in_coverage_denominator():
    truth = np.array([[0., 0.], [3., 0.], [7., 0.]])
    errors, total = spacing_errors(truth, truth[[0, 2]], truth)
    assert total == 2
    assert errors.shape == (0, 2)
