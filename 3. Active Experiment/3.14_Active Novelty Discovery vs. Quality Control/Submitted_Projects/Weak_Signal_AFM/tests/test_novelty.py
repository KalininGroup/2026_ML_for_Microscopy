import numpy as np
import pytest

import novelty
from twin import ArrayTwin

VOLTS = np.linspace(0, 1.25, 128)
SHAPE = np.expm1(VOLTS / 0.3) / np.expm1(1.25 / 0.3)  # a current-voltage curve that rises smoothly to 1


def iv_curve(amplitude=1.0, noise=0.002, seed=0):
    return amplitude * (SHAPE + np.random.default_rng(seed).normal(0, noise, VOLTS.size))


def iv_twin(size=24, seed=0):
    """Smooth amplitude map, visible in the overview image, times a rising current-voltage curve."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:size, 0:size]
    amplitude = 1 + 0.5 * np.sin(rows / 4) * np.cos(cols / 5)
    spectra = amplitude[..., None] * SHAPE + rng.normal(0, 0.002, (size, size, VOLTS.size))
    return ArrayTwin(amplitude + rng.normal(0, 0.01, amplitude.shape), spectra, VOLTS)


# --- injected artifacts ---------------------------------------------------------------------------------------------

def test_artifact_twin_passes_clean_curves_at_rate_zero():
    inner = iv_twin()
    twin = novelty.ArtifactTwin(inner, rate=0.0)
    np.testing.assert_array_equal(twin.measure(3, 4), inner.full_spectra_for_scoring()[3, 4])
    assert twin.n_measured == 1 and twin.log == [(3, 4, None)]
    np.testing.assert_array_equal(twin.overview(), inner.overview())
    np.testing.assert_array_equal(twin.energy, VOLTS)


def test_artifact_twin_corrupts_every_call_at_rate_one_and_logs_kind():
    inner = iv_twin()
    clean = inner.full_spectra_for_scoring()[5, 5].copy()
    twin = novelty.ArtifactTwin(inner, rate=1.0, seed=1)
    for _ in range(40):
        assert not np.array_equal(twin.measure(5, 5), clean)
    assert {kind for _, _, kind in twin.log} == set(novelty.ARTIFACT_KINDS)
    np.testing.assert_array_equal(twin.full_spectra_for_scoring()[5, 5], clean)  # the answer stays clean


def test_artifact_twin_redraws_on_every_call():
    twin = novelty.ArtifactTwin(iv_twin(), rate=0.5, seed=2)
    curves = [twin.measure(7, 7) for _ in range(30)]
    kinds = [kind for _, _, kind in twin.log]
    assert None in kinds and any(kinds)  # measuring the same point again can come back clean
    corrupted = [c for c, k in zip(curves, kinds) if k]
    assert not all(np.array_equal(corrupted[0], c) for c in corrupted[1:])


def test_corrupt_makes_each_kind():
    curve, rng = iv_curve(), np.random.default_rng(3)
    top = curve.max()
    spike = novelty.corrupt(curve, "spike", rng)
    changed = np.flatnonzero(spike != curve)
    assert 1 <= changed.size <= 3 and np.all(np.diff(changed) == 1) and spike.max() >= 5 * top
    flat = novelty.corrupt(curve, "flat top", rng)
    assert 0.2 * top <= flat.max() <= 0.6 * top and np.array_equal(flat, np.minimum(curve, flat.max()))
    assert np.abs(novelty.corrupt(curve, "lost contact", rng)).max() < 0.05 * top
    burst = novelty.corrupt(curve, "noise burst", rng) - curve
    assert 0.15 * top <= burst.std() <= 0.55 * top


# --- planted regions ------------------------------------------------------------------------------------------------

def test_plant_regions_scales_inside_and_keeps_image():
    inner = iv_twin()
    clean = inner.full_spectra_for_scoring().copy()
    planted, masks = novelty.plant_regions(inner, [(10, 12, 3, 20.0), (4, 4, 2, 0.1)])
    spectra = planted.full_spectra_for_scoring()
    np.testing.assert_allclose(spectra[10, 12], 20.0 * clean[10, 12])
    np.testing.assert_allclose(spectra[4, 4], 0.1 * clean[4, 4], rtol=1e-3)  # the first region's fade reaches here
    np.testing.assert_allclose(spectra[20, 20], clean[20, 20], rtol=1e-6)  # far from both regions
    assert masks[0][10, 12] and masks[0].sum() == 29 and not masks[0][10, 16]  # disc of radius 3
    np.testing.assert_array_equal(planted.overview(), inner.overview())  # invisible in the image
    np.testing.assert_array_equal(inner.full_spectra_for_scoring(), clean)  # the original is untouched


# --- shape check ----------------------------------------------------------------------------------------------------

def test_check_shape_names_each_artifact():
    assert novelty.HARD == {"spike", "flat top", "noisy"} and novelty.SOFT == {"no rise"}
    expected = {"spike": "spike", "flat top": "flat top", "noise burst": "noisy", "lost contact": "no rise"}
    for seed in range(20):
        curve, rng = iv_curve(seed=seed), np.random.default_rng(seed)
        assert novelty.check_shape(curve) is None
        for kind, reason in expected.items():
            assert novelty.check_shape(novelty.corrupt(curve, kind, rng)) == reason, (seed, kind)


def test_check_shape_on_recorded_curves():
    """Thresholds were set on these 2,500 recorded curves before any comparison was run."""
    pytest.importorskip("mexpsimu")
    from twin import MexpsimuTwin

    curves = MexpsimuTwin("artificial_defect_cAFM").full_spectra_for_scoring().reshape(-1, 128)
    assert np.mean([novelty.check_shape(c) is not None for c in curves]) <= 0.02
    for k, kind in enumerate(novelty.ARTIFACT_KINDS):
        rng = np.random.default_rng(k)
        reasons = [novelty.check_shape(novelty.corrupt(c, kind, rng)) for c in curves]
        wanted = novelty.SOFT | novelty.HARD if kind == "lost contact" else novelty.HARD
        assert np.mean([r in wanted for r in reasons]) >= 0.95, kind


# --- neighbours -----------------------------------------------------------------------------------------------------

def test_pick_neighbours_prefers_the_left_right_pair():
    free = {(5, 4), (5, 6), (4, 5), (6, 5)}
    assert novelty.pick_neighbours((5, 5), free) == [(5, 4), (5, 6)]


def test_pick_neighbours_falls_back_to_up_down_then_two_pixels_away():
    assert novelty.pick_neighbours((5, 5), {(5, 6), (4, 5), (6, 5)}) == [(4, 5), (6, 5)]
    assert novelty.pick_neighbours((5, 5), {(5, 6), (5, 3), (5, 7)}) == [(5, 3), (5, 7)]


def test_pick_neighbours_at_the_edge_returns_what_is_free():
    assert novelty.pick_neighbours((0, 0), {(0, 1), (9, 9)}) == [(0, 1)]
    assert novelty.pick_neighbours((0, 0), set()) == []


def test_agrees_when_the_neighbour_is_closer_to_the_odd_value_than_to_the_model():
    assert novelty.agrees(-9.0, -9.2, -10.5)  # the neighbour is high too: a region
    assert not novelty.agrees(-9.0, -10.4, -10.5)  # the neighbour is what the model expected: an isolated point


def test_judge_neighbours():
    # each neighbour: (its value, its shape-check result, what the model expected there)
    assert novelty.judge_neighbours(-9.0, [(-9.1, None, -10.5)]) == (True, ["novelty"])
    assert novelty.judge_neighbours(-9.0, [(-10.4, None, -10.5)]) == (False, ["normal"])
    assert novelty.judge_neighbours(-11.5, [(-11.4, "no rise", -10.5)]) == (True, ["novelty"])  # an insulating region
    assert novelty.judge_neighbours(-9.0, [(-13.0, "no rise", -10.5)]) == (False, ["artifact"])  # a bad contact nearby


def test_a_neighbour_that_is_an_artifact_never_agrees():
    assert novelty.judge_neighbours(-9.0, [(-9.1, "spike", -10.5), (-10.4, None, -10.5)]) == (False, ["artifact", "normal"])


# --- the loop with the checks ---------------------------------------------------------------------------------------

def band_mean(curve):
    return float(np.log10(max(np.mean(curve[VOLTS >= 1.0]), 1e-13)))


def test_run_checked_spends_exactly_the_budget():
    twin = novelty.ArtifactTwin(iv_twin(), rate=0.2, seed=0)
    run = novelty.run_checked(twin, band_mean, "uncertainty", n_seed=10, budget=30)
    assert twin.n_measured == 40
    assert len(run.measured) == len(run.values) == len(run.decisions) == len(run.reasons) == len(run.roles) == len(run.used) == 40
    seen = [tuple(p) for p in run.measured]
    assert len(set(seen)) == 40 - run.roles.count("repeat")  # a pixel is measured twice only to check a lone odd point
    assert all(seen[i] in seen[:i] for i, role in enumerate(run.roles) if role == "repeat")
    assert set(run.decisions) <= {"normal", "artifact", "novelty", "unconfirmed", "one pixel"}
    assert run.roles[:10] == ["seed"] * 10


def test_run_checked_keeps_injected_spikes_out_of_the_model():
    inner = iv_twin()
    clean = inner.full_spectra_for_scoring().copy()
    twin = novelty.ArtifactTwin(inner, rate=0.3, kinds=("spike",), seed=1)
    run = novelty.run_checked(twin, band_mean, "uncertainty", n_seed=10, budget=30)
    spikes = [k for k, (_, _, kind) in enumerate(twin.log) if kind]
    assert len(spikes) >= 5
    assert np.mean([run.decisions[k] == "artifact" for k in spikes]) >= 0.9
    for k in spikes:  # a spike that changed the measured number never reaches the model
        (r, c, _) = twin.log[k]
        if abs(run.values[k] - band_mean(clean[r, c])) > 1e-6:
            assert not run.used[k]


def test_run_checked_keeps_a_planted_region():
    planted, (mask,) = novelty.plant_regions(iv_twin(), [(11, 11, 4, 30.0)])
    run = novelty.run_checked(planted, band_mean, "spread", n_seed=10, budget=30)
    inside = [bool(mask[r, c]) for r, c in run.measured]
    assert any(d == "novelty" for d, i in zip(run.decisions, inside) if i)
    assert not any(d == "artifact" for d, i in zip(run.decisions, inside) if i)  # new physics is never thrown away
    assert np.isfinite(run.rmse)


def test_odd_point_without_free_neighbours_is_unconfirmed_and_kept():
    size = 12  # with window 11 only the four centre pixels can be measured
    rows, cols = np.mgrid[0:size, 0:size]
    spectra = np.broadcast_to(SHAPE, (size, size, VOLTS.size)).copy()
    spectra[5, 5] = np.random.default_rng(0).normal(0, 0.002, VOLTS.size)  # no rise at all
    twin = ArrayTwin(np.ones((size, size)) + 0.01 * rows + 0.02 * cols, spectra, VOLTS)
    run = novelty.run_checked(twin, band_mean, "uncertainty", n_seed=4, budget=0)
    k = [tuple(p) for p in run.measured].index((5, 5))
    assert run.decisions[k] == "unconfirmed" and run.used[k]


def test_run_checked_survives_when_every_measurement_is_an_artifact():
    twin = novelty.ArtifactTwin(iv_twin(), rate=1.0, kinds=("spike",), seed=4)
    run = novelty.run_checked(twin, band_mean, "ucb", n_seed=10, budget=20)
    assert twin.n_measured == 30 and run.decisions.count("artifact") >= 27


# --- comparison -----------------------------------------------------------------------------------------------------

def small_comparison():
    planted, masks = novelty.plant_regions(iv_twin(), [(11, 11, 4, 30.0)])
    make_twin = lambda: novelty.plant_regions(iv_twin(), [(11, 11, 4, 30.0)])[0]
    return novelty.compare_checked(make_twin, band_mean, masks, strategies=("random", "spread"), seeds=range(2),
                                   rate=0.2, n_seed=5, budget=15), masks


def test_compare_checked_scores_the_plain_loop_and_the_checked_loop():
    (table, runs), masks = small_comparison()
    assert set(table) == {(setup, s) for setup in novelty.SETUPS for s in ("random", "spread")}
    for (setup, strategy), row in table.items():
        assert len(runs[setup][strategy]) == 2 and len(row["found"]) == len(masks)
        assert 0 <= row["caught"] <= row["injected"] and 0 <= row["reached_model"] <= row["injected"]
        if setup == "artifacts":  # the plain loop trusts every measurement
            assert row["confirmed"] is None and row["caught"] == 0 and row["reached_model"] == row["injected"]
            assert row["neighbour_measurements"] == 0 and row["false_alarms"] == 0
        else:
            assert len(row["confirmed"]) == len(masks)


def test_decision_table_text_has_a_row_per_setup_and_strategy():
    (table, _), _ = small_comparison()
    lines = novelty.decision_table_text(table, ["spot"]).splitlines()
    assert len(lines) == 2 + len(table) and "spot" in lines[0]


def test_plot_decisions_marks_every_kind_of_decision_that_occurred():
    import matplotlib.pyplot as plt

    (_, runs), masks = small_comparison()
    run = runs["artifacts + checks"]["spread"][0]
    fig, ax = plt.subplots()
    novelty.plot_decisions(run, np.zeros((24, 24)), ax, masks)
    labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert {d for d in run.decisions} <= labels
    plt.close(fig)


# --- found in the final review --------------------------------------------------------------------------------------

def test_odd_point_whose_neighbours_are_all_artifacts_is_unconfirmed_and_kept():
    size = 12  # with window 11 only the four centre pixels can be measured
    rows, cols = np.mgrid[0:size, 0:size]
    spectra = np.broadcast_to(SHAPE, (size, size, VOLTS.size)).copy()
    spectra[5, 5] = np.random.default_rng(0).normal(0, 0.002, VOLTS.size)  # no rise: ask the neighbours
    spectra[5, 6, 60] = spectra[6, 5, 60] = spectra[6, 6, 60] = 50.0  # every possible neighbour is a spike
    twin = ArrayTwin(np.ones((size, size)) + 0.01 * rows + 0.02 * cols, spectra, VOLTS)
    run = novelty.run_checked(twin, band_mean, "uncertainty", n_seed=1, budget=3)
    k = [tuple(p) for p in run.measured].index((5, 5))
    assert run.decisions[k] == "unconfirmed" and run.used[k]  # no usable answer is no evidence against it


def test_final_map_comes_from_a_freshly_tuned_model():
    from sampling import GPModel, default_features

    twin = novelty.ArtifactTwin(iv_twin(), rate=0.2, seed=0)
    run = novelty.run_checked(twin, band_mean, "spread", n_seed=10, budget=31)
    features, coords = default_features(twin.overview(), 11)
    index_of = {tuple(c): i for i, c in enumerate(coords)}
    keep = [index_of[tuple(p)] for p, u in zip(run.measured, run.used) if u]
    fresh = GPModel()
    fresh.fit(features[keep], run.values[run.used])
    np.testing.assert_allclose(run.prediction, fresh.predict(features)[0])


def test_run_checked_counts_its_own_measurements_on_a_used_twin():
    twin = iv_twin()
    twin.measure(7, 7), twin.measure(8, 8)  # used before, for example to look at two curves
    run = novelty.run_checked(twin, band_mean, "uncertainty", n_seed=10, budget=30)
    assert len(run.measured) == 40 and twin.n_measured == 42


def test_compare_checked_gives_both_loops_the_same_budget_by_default():
    make_twin = lambda: iv_twin()
    _, runs = novelty.compare_checked(make_twin, band_mean, [], strategies=("random",), seeds=range(1), rate=0.1)
    assert len(runs["artifacts"]["random"][0].measured) == len(runs["artifacts + checks"]["random"][0].measured) == 50


def test_compare_checked_passes_check_settings_only_to_the_checked_loop():
    _, runs = novelty.compare_checked(lambda: iv_twin(), band_mean, [], strategies=("random",), seeds=range(1),
                                      n_seed=5, budget=10, z=2.0, follow_up=2, radius=3)
    assert len(runs["artifacts + checks"]["random"][0].measured) == 15


def test_confirmed_counts_only_clean_measurements():
    from types import SimpleNamespace

    mask = np.zeros((4, 4), bool)
    mask[1, 1] = True
    run = SimpleNamespace(measured=np.array([[1, 1], [2, 2]]), decisions=["novelty", "normal"], used=np.array([True, True]),
                          artifacts=["lost contact", None], roles=["chosen", "chosen"], rmse=0.5, truth=np.ones(16))
    assert novelty._score([run], [mask], checked=True)["confirmed"] == [0]  # an artifact inside a region is no discovery


def test_compare_checked_pairs_each_checked_run_with_the_plain_run_of_the_same_seed():
    (table, runs), _ = small_comparison()
    for strategy in ("random", "spread"):
        plain, checked = runs["artifacts"][strategy], runs["artifacts + checks"][strategy]
        change = [(c.rmse - p.rmse[-1]) / p.truth.std() for p, c in zip(plain, checked)]
        row = table["artifacts + checks", strategy]
        assert row["change"] == pytest.approx(np.mean(change))
        assert row["change_se"] == pytest.approx(np.std(change, ddof=1) / np.sqrt(len(change)))
        assert row["better_in"] == sum(d < 0 for d in change)


# --- measure a lone odd point again ---------------------------------------------------------------------------------

class FirstReadingBad(ArrayTwin):
    """The first measurement of one pixel loses contact (only noise is left); every later one is clean."""

    def __init__(self, image, spectra, energy, bad):
        super().__init__(image, spectra, energy)
        self.bad = bad

    def measure(self, row, col):
        curve = super().measure(row, col)
        if (row, col) == self.bad:
            self.bad = None
            return np.random.default_rng(0).normal(0, 0.002, curve.size)
        return curve


def lone_point_twin(odd=None, twin_class=ArrayTwin, **extra):
    """13 x 13, so with window 11 the 3 x 3 centre can be measured. Every curve rises, except `odd` at (6, 6)."""
    size = 13
    rows, cols = np.mgrid[0:size, 0:size]
    spectra = np.broadcast_to(SHAPE, (size, size, VOLTS.size)).copy()
    if odd is not None:
        spectra[6, 6] = odd
    return twin_class(np.ones((size, size)) + 0.01 * rows + 0.02 * cols, spectra, VOLTS, **extra)


def seed_starting_at(pixel):
    """The `seed` that makes run_checked's single seed point the given pixel of the 3 x 3 centre."""
    index = (pixel[0] - 5) * 3 + (pixel[1] - 5)
    return next(k for k in range(1000) if np.random.default_rng([k, 0]).choice(9, 1, replace=False)[0] == index)


FLAT = np.random.default_rng(1).normal(0, 0.002, VOLTS.size)  # does not rise: a real one-pixel insulating spot


def test_lone_odd_point_that_repeats_is_kept_as_one_pixel_without_follow_up():
    run = novelty.run_checked(lone_point_twin(FLAT), band_mean, "random", n_seed=1, budget=5, seed=seed_starting_at((6, 6)))
    assert tuple(run.measured[0]) == tuple(run.measured[3]) == (6, 6)
    assert run.roles == ["seed", "neighbour", "neighbour", "repeat", "chosen", "chosen"]  # no follow-up around it
    assert run.decisions[:4] == ["one pixel", "normal", "normal", "one pixel"]
    assert run.reasons[0] == "repeats; neighbours differ" and all(run.used)


def test_lone_odd_point_that_does_not_repeat_is_an_artifact_and_the_clean_repeat_is_kept():
    twin = lone_point_twin(twin_class=FirstReadingBad, bad=(6, 6))
    run = novelty.run_checked(twin, band_mean, "random", n_seed=1, budget=5, seed=seed_starting_at((6, 6)))
    assert run.roles[3] == "repeat" and tuple(run.measured[3]) == (6, 6)
    assert (run.decisions[0], run.reasons[0], bool(run.used[0])) == ("artifact", "did not repeat", False)
    assert run.decisions[3] == "normal" and run.used[3]  # the second, clean reading still maps the pixel


def test_lone_odd_point_without_budget_to_measure_again_is_unconfirmed_and_kept():
    run = novelty.run_checked(lone_point_twin(FLAT), band_mean, "random", n_seed=1, budget=2, seed=seed_starting_at((6, 6)))
    assert len(run.measured) == 3 and "repeat" not in run.roles
    assert (run.decisions[0], run.reasons[0], bool(run.used[0])) == ("unconfirmed", "no budget left to measure again", True)


def test_score_counts_lone_points_kept_and_repeat_measurements():
    from types import SimpleNamespace

    run = SimpleNamespace(measured=np.array([[1, 1], [1, 2], [1, 1]]), decisions=["one pixel", "normal", "one pixel"],
                          used=np.array([True, True, True]), artifacts=[None, None, None],
                          roles=["chosen", "neighbour", "repeat"], rmse=0.5, truth=np.ones(16))
    row = novelty._score([run], [], checked=True)
    assert (row["one_pixel"], row["repeat_measurements"], row["neighbour_measurements"]) == (1, 1, 1)


def test_decision_table_text_shows_lone_points_and_repeats():
    (table, _), _ = small_comparison()
    lines = novelty.decision_table_text(table, ["spot"]).splitlines()
    assert "Kept as one pixel" in lines[0] and "repeat" in lines[0]
    assert all(line.count("|") == lines[0].count("|") for line in lines)


def test_plot_decisions_marks_lone_points():
    import matplotlib.pyplot as plt

    run = novelty.run_checked(lone_point_twin(FLAT), band_mean, "random", n_seed=1, budget=5, seed=seed_starting_at((6, 6)))
    fig, ax = plt.subplots()
    novelty.plot_decisions(run, np.zeros((13, 13)), ax)
    assert "one pixel" in {t.get_text() for t in ax.get_legend().get_texts()}
    plt.close(fig)



def test_judge_repeat():
    first, expected = -1.0, 0.0  # the odd reading, and the model's expectation at that pixel
    assert novelty.judge_repeat(first, -1.0, None, expected) == "one pixel"  # the same again
    assert novelty.judge_repeat(first, -1.0, "no rise", expected) == "one pixel"  # a flat curve, flat again
    assert novelty.judge_repeat(first, -0.1, None, expected) == "artifact"  # a clean reading, as expected: did not repeat
    assert novelty.judge_repeat(first, -1.0, "spike", expected) == "unconfirmed"  # an artifact proves nothing either way
    assert novelty.judge_repeat(first, -0.1, "no rise", expected) == "unconfirmed"  # a flagged reading that disagrees
