import matplotlib.pyplot as plt
import numpy as np
import pytest

import plots
import sampling
from twin import synthetic_twin


@pytest.fixture(scope="module")
def result():
    return sampling.compare(lambda: synthetic_twin(size=20, seed=0), lambda s: float(s.sum()), n_seed=5, budget=4, seeds=(0, 1), window=5)


@pytest.mark.parametrize("metric", ["rmse", "gap"])
def test_learning_curve_shows_the_mean_at_the_right_number_of_spectra(result, metric):
    _, runs = result
    ax = plots.learning_curves(runs, metric).axes[0]
    assert [line.get_label() for line in ax.lines] == list(sampling.STRATEGIES)
    scale = runs["random"][0].truth.std() if metric == "rmse" else 1.0
    expected = np.mean([getattr(r, metric) for r in runs["random"]], axis=0) / scale
    assert ax.lines[0].get_xdata().tolist() == [5, 6, 7, 8, 9]
    assert np.allclose(ax.lines[0].get_ydata(), expected)
    plt.close("all")


def test_maps_put_every_measured_point_on_its_own_pixel(result):
    _, runs = result
    run, image = runs["uncertainty"][0], synthetic_twin(size=20, seed=0).overview()
    axes = plots.maps(image, run).axes
    shown, points = axes[0].images[0].get_array(), axes[0].collections[0].get_offsets()
    for (row, col), (x, y) in zip(run.measured, points):
        assert shown[int(y), int(x)] == image[row, col]
    plt.close("all")


def test_table_has_one_row_per_strategy(result):
    table, _ = result
    assert len(plots.table_text(table).splitlines()) == 2 + len(sampling.STRATEGIES)
