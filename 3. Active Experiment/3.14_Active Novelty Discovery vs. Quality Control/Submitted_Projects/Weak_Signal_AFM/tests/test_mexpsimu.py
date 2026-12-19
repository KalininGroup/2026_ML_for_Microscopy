from pathlib import Path

import numpy as np
import pytest

mexpsimu = pytest.importorskip("mexpsimu")

from twin import MexpsimuTwin  # noqa: E402


def test_wraps_a_bundled_data_set_and_really_moves_the_tip():
    twin = MexpsimuTwin("artificial_defect_cAFM")
    data = twin.scope.dataset
    np.testing.assert_array_equal(twin.overview(), data.channels["image"])
    np.testing.assert_array_equal(twin.energy, twin.scope.excitation_waveform)
    np.testing.assert_array_equal(twin.measure(3, 7), data.spectra[3, 7])
    assert twin.n_measured == 1
    assert (twin.scope.position.row, twin.scope.position.col) == (3, 7)
    np.testing.assert_array_equal(twin.full_spectra_for_scoring(), data.spectra)


def test_a_point_outside_the_scan_is_refused_and_not_counted():
    twin = MexpsimuTwin("artificial_defect_cAFM")
    with pytest.raises(IndexError):
        twin.measure(50, 0)
    assert twin.n_measured == 0


def test_a_finer_image_is_sampled_at_the_spectroscopy_grid():
    image = np.arange(64.0).reshape(8, 8)
    data = mexpsimu.ScanDataset("t", Path("t.npz"), {"image": image}, spectra=np.zeros((4, 4, 3)), recorded_voltage=np.arange(3.0))
    twin = MexpsimuTwin(data)
    nearest = [0, 2, 5, 7]  # grid points 0, 1/3, 2/3 and 1 of the scan fall on these image pixels
    np.testing.assert_array_equal(twin.overview(), image[np.ix_(nearest, nearest)])
