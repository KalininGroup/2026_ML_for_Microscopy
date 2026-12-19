import cascade_hunters as ch
import numpy as np

from cascade_sol.data.canonical import (
    BIAS_MV,
    FILLING,
    GATE_VOLTS_PER_ELECTRON,
    canonical_map,
    canonical_pseudo_experiment,
)


def test_official_map_only_changes_by_the_column_normalization():
    experiment = ch.load_pseudo(ch.pseudo_ids("dev")[0])
    result = canonical_pseudo_experiment(experiment)
    measured_columns = np.isfinite(result).any(axis=0)
    measured_gates = FILLING[measured_columns] * GATE_VOLTS_PER_ELECTRON
    normalized = experiment["didv"] / experiment["didv"].mean(axis=0)
    np.testing.assert_allclose(measured_gates, experiment["gate"], atol=1e-6)
    np.testing.assert_allclose(result[:, measured_columns], normalized, rtol=1e-3, atol=1e-4)


def test_map_on_another_grid_keeps_its_axes_and_marks_what_was_not_measured():
    def tilted_plane(bias_mv, filling):
        return 10 + 0.05 * bias_mv[:, None] + 0.3 * filling

    bias_mv, filling = np.linspace(-40, 40, 551), np.linspace(-2, 4.5, 160)
    result = canonical_map(tilted_plane(bias_mv, filling), bias_mv, filling)
    measured_rows = np.isfinite(result).any(axis=1)
    measured_columns = np.isfinite(result).any(axis=0)
    assert np.abs(BIAS_MV[measured_rows]).max() < 40.5
    assert FILLING[measured_columns].min() > -2.1

    expected = tilted_plane(BIAS_MV[measured_rows], FILLING[measured_columns])
    normalized = expected / expected.mean(axis=0)
    measured = result[np.ix_(measured_rows, measured_columns)]
    without_border = (slice(1, -1), slice(1, -1))
    np.testing.assert_allclose(measured[without_border], normalized[without_border], rtol=2e-3)
