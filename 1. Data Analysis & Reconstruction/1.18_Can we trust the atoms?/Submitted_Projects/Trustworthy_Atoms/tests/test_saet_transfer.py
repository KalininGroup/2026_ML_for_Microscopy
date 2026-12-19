import numpy as np

from atoms_challenge.saet_transfer import reference_points


def test_processed_reference_uses_xy_and_excludes_border():
    image = np.zeros((48, 56))
    image[12, 31] = 4
    image[36, 22] = 3
    image[1, 41] = 5
    np.testing.assert_array_equal(reference_points(image), [[31, 12], [22, 36]])


def test_scale_agreement_uses_physical_radius_and_one_to_one_matches():
    from atoms_challenge.saet_transfer import agreement_fraction

    primary = [[0, 0], [1, 0]]
    comparison = [[0.5, 0]]
    assert agreement_fraction(primary, comparison, .02) == 2 / 3
    assert agreement_fraction(primary, comparison, .10) == 0
    assert agreement_fraction([], [], .02) == 0


def test_row_offset_fraction_distinguishes_stripes_from_cross_row_texture():
    import numpy as np

    from atoms_challenge.saet_transfer import row_offset_fraction

    rows, columns = np.indices((32, 32))
    texture = (-1.) ** (rows + columns)
    striped = texture + 3 * (-1.) ** rows
    assert row_offset_fraction(texture) == 0
    assert row_offset_fraction(striped) > .5
    assert row_offset_fraction(2 * striped + 100) == row_offset_fraction(striped)
    assert row_offset_fraction(np.ones((8, 8))) == 0


def test_gradient_energy_drops_under_blur_and_is_intensity_invariant():
    import numpy as np
    from scipy.ndimage import gaussian_filter

    from atoms_challenge.saet_transfer import gradient_energy_fraction

    rows, columns = np.indices((48, 48))
    image = (-1.) ** (rows + columns) + np.cos(columns / 4)
    blurred = gaussian_filter(image, 2)
    assert gradient_energy_fraction(image) > .25
    assert gradient_energy_fraction(blurred) < .25
    np.testing.assert_allclose(gradient_energy_fraction(3 * blurred + 7),
                               gradient_energy_fraction(blurred))
    assert gradient_energy_fraction(np.ones((8, 8))) == 0


def test_smooth_readout_requires_both_lattice_support_checks():
    from atoms_challenge.saet_transfer import supported_blur_readout

    assert supported_blur_readout(.15, .95, .98)
    assert not supported_blur_readout(.15, .89, .98)
    assert not supported_blur_readout(.15, .95, .96)
    assert supported_blur_readout(.25, .89, .96)


def test_dense_blur_readout_recovers_only_supported_smooth_views():
    from atoms_challenge.saet_transfer import dense_blur_readout

    assert dense_blur_readout(.056, .928, .956)
    assert not dense_blur_readout(.204, .831, .955)
    assert not dense_blur_readout(.079, .839, .947)
