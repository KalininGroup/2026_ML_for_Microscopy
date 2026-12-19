import numpy as np
import pytest

import sampling
from twin import ArrayTwin, synthetic_twin


def sum_property(spectrum):
    return float(np.sum(spectrum))


def test_array_twin_counts_measurements_and_returns_the_right_pixel():
    image = np.arange(12.0).reshape(3, 4)
    spectra = np.arange(24.0).reshape(3, 4, 2)
    twin = ArrayTwin(image, spectra)
    assert np.array_equal(twin.measure(2, 1), spectra[2, 1])
    assert twin.n_measured == 1


def test_array_twin_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        ArrayTwin(np.zeros((3, 4)), np.zeros((4, 3, 2)))


def test_array_twin_rejects_points_outside_the_image():
    twin = ArrayTwin(np.zeros((3, 4)), np.zeros((3, 4, 2)))
    with pytest.raises(IndexError):
        twin.measure(-1, 0)
    with pytest.raises(IndexError):
        twin.measure(0, 4)


def test_scoring_data_does_not_count_as_a_measurement():
    twin = synthetic_twin(size=20, seed=0)
    twin.full_spectra_for_scoring()
    assert twin.n_measured == 0


def test_patch_features_are_centred_on_the_pixel():
    image = np.zeros((15, 15))
    image[7, 9] = 1.0
    patches, coords = sampling.extract_patches(image, window=5)
    i = int(np.flatnonzero((coords == [7, 9]).all(axis=1))[0])
    assert patches[i, 2, 2] == 1.0
    assert coords.min() == 2 and coords.max() == 12


def test_even_window_is_rejected():
    with pytest.raises(ValueError):
        sampling.extract_patches(np.zeros((10, 10)), window=4)


@pytest.mark.parametrize("strategy", sampling.STRATEGIES)
def test_each_strategy_uses_exactly_the_budget_and_never_repeats_a_point(strategy):
    twin = synthetic_twin(size=24, seed=1)
    run = sampling.run_experiment(twin, sum_property, strategy, n_seed=6, budget=10, seed=0, window=5)
    assert twin.n_measured == 16
    assert len(run.measured) == 16
    assert len({tuple(p) for p in run.measured}) == 16
    assert len(run.rmse) == 11  # after the seed points, then after every new point


def test_all_strategies_start_from_the_same_seed_points():
    starts = []
    for strategy in sampling.STRATEGIES:
        run = sampling.run_experiment(synthetic_twin(size=24, seed=1), sum_property, strategy, n_seed=6, budget=2, seed=3, window=5)
        starts.append((run.measured[:6].tolist(), run.rmse[0]))
    assert all(s == starts[0] for s in starts)


def test_same_seed_gives_the_same_run():
    runs = [
        sampling.run_experiment(synthetic_twin(size=24, seed=1), sum_property, "uncertainty", n_seed=6, budget=5, seed=2, window=5)
        for _ in range(2)
    ]
    assert np.array_equal(runs[0].measured, runs[1].measured)


def test_choosing_points_does_not_depend_on_the_hidden_truth():
    """Change every pixel that was not measured: the chosen points must stay the same."""
    image = synthetic_twin(size=24, seed=1).overview()
    spectra = synthetic_twin(size=24, seed=1).full_spectra_for_scoring()
    for strategy in sampling.STRATEGIES:
        first = sampling.run_experiment(ArrayTwin(image, spectra), sum_property, strategy, n_seed=6, budget=8, seed=0, window=5)
        changed = np.random.default_rng(9).normal(size=spectra.shape) * 50
        rows, cols = first.measured.T
        changed[rows, cols] = spectra[rows, cols]
        second = sampling.run_experiment(ArrayTwin(image, changed), sum_property, strategy, n_seed=6, budget=8, seed=0, window=5)
        assert np.array_equal(first.measured, second.measured), strategy


def test_model_learns_the_synthetic_map():
    twin = synthetic_twin(size=30, seed=0)
    run = sampling.run_experiment(twin, sum_property, "uncertainty", n_seed=8, budget=40, seed=0, window=5)
    assert run.rmse[-1] < 0.5 * run.truth.std()


def test_budget_larger_than_the_image_is_rejected():
    with pytest.raises(ValueError):
        sampling.run_experiment(synthetic_twin(size=10, seed=0), sum_property, "random", n_seed=5, budget=500, window=5)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        sampling.run_experiment(synthetic_twin(size=20, seed=0), sum_property, "magic", n_seed=5, budget=2, window=5)


def test_compare_summarises_every_strategy_over_every_seed():
    table, runs = sampling.compare(lambda: synthetic_twin(size=20, seed=0), sum_property, n_seed=5, budget=4, seeds=(0, 1), window=5)
    assert set(table) == set(sampling.STRATEGIES)
    assert all(len(runs[s]) == 2 for s in sampling.STRATEGIES)
    for strategy in sampling.STRATEGIES:
        finals = [r.rmse[-1] for r in runs[strategy]]
        assert table[strategy]["final_rmse_mean"] == pytest.approx(np.mean(finals))


def test_model_recovers_after_a_misleading_start():
    """Reusing the previous kernel as the starting point left this exact case predicting only the average."""
    rng = np.random.default_rng(8)
    x = rng.uniform(-2, 2, (60, 6))
    y = np.sin(2 * x[:, 0]) + x[:, 1]
    model = sampling.GPModel(refit_every=1)
    model.fit(x[:10], rng.normal(size=10))
    model.fit(x[:40], y[:40])
    mean, _ = model.predict(x[40:])
    assert np.sqrt(np.mean((mean - y[40:]) ** 2)) < 0.7 * y.std()


def test_features_contain_the_brightness_of_the_pixel_itself():
    image = np.random.default_rng(0).normal(size=(20, 20))
    features, coords = sampling.default_features(image, window=5)
    own = image[coords[:, 0], coords[:, 1]]
    assert max(abs(np.corrcoef(column, own)[0, 1]) for column in features.T) > 0.999


def test_every_run_gets_its_own_fresh_model():
    """A model shared between runs would carry what it learned in one run into the next."""
    built = []

    class Recorder(sampling.GPModel):
        def __init__(self):
            super().__init__()
            self.fits = 0
            built.append(self)

        def fit(self, x, y):
            self.fits += 1
            super().fit(x, y)

    sampling.compare(lambda: synthetic_twin(size=20, seed=0), sum_property, strategies=("random", "ucb"), n_seed=5, budget=3, seeds=(0, 1), window=5, make_model=Recorder)
    assert [m.fits for m in built] == [4, 4, 4, 4]


def test_custom_features_reach_the_model():
    seen = []

    class Recorder(sampling.GPModel):
        def fit(self, x, y):
            seen.append(x.shape[1])
            super().fit(x, y)

    sampling.run_experiment(synthetic_twin(size=20, seed=0), sum_property, "random", n_seed=5, budget=1, window=5, make_model=Recorder, make_features=sampling.patch_pixels)
    assert seen == [25, 25]
