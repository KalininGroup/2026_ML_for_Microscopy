"""The isolation-forest baseline: what it sees, how it is scored, and that it gets the same scans as our checks."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mexpsimu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import isolation_baseline as baseline
import novelty
import threshold_sweep

VOLTAGE = np.linspace(0, 1.25, 128)


def rising(scale=1.0, seed=0):
    return scale * (np.exp(3 * VOLTAGE) - 1 + np.random.default_rng(seed).normal(0, 0.05, VOLTAGE.size))


def test_a_bad_curve_among_good_ones_gets_the_highest_number():
    curves = np.array([rising(seed=k) for k in range(30)])
    curves[7] = novelty.corrupt(curves[7], "noise burst", np.random.default_rng(0))
    for name in ("shape", "shape numbers"):
        scores = baseline.scores(baseline.INPUTS[name](curves), seed=0)
        assert baseline.unusual(scores).argmax() == 7, name
    assert list(baseline.unusual([-0.4, -0.7123])) == [400, 712]


def test_the_shape_input_does_not_see_how_large_the_current_is():
    one, many = rising()[None], 20 * rising()[None]
    np.testing.assert_allclose(baseline.INPUTS["shape"](one), baseline.INPUTS["shape"](many))
    assert not np.allclose(baseline.INPUTS["current"](one), baseline.INPUTS["current"](many))


@pytest.mark.parametrize("kind", [None, *novelty.ARTIFACT_KINDS])
def test_the_shape_numbers_hold_what_our_shape_check_uses(kind):
    for seed in range(20):
        curve = rising(seed=seed) if kind is None else novelty.corrupt(rising(seed=seed), kind, np.random.default_rng(seed))
        trend, at_top, noise, jump = baseline.INPUTS["shape numbers"](curve[None])[0]
        reason = "no rise" if abs(trend) < 0.3 else "flat top" if at_top >= 3 else "noisy" if noise > 0.05 else "spike" if jump > 0.5 else None
        assert reason == novelty.check_shape(curve)


def test_the_last_input_adds_the_number_we_map():
    curves = threshold_sweep.sample()[1][10:13, 20]
    both = baseline.INPUTS["shape numbers + current"](curves)
    np.testing.assert_allclose(both[:, :4], baseline.INPUTS["shape numbers"](curves))
    np.testing.assert_allclose(both[:, 4], [baseline.measure_property(curve) for curve in curves])


def test_both_cut_offs_are_the_ones_in_scikit_learn():
    from sklearn.ensemble import IsolationForest

    data = np.random.default_rng(1).normal(size=(50, 4))
    scores = baseline.scores(data, seed=3)
    for rule, contamination in (("5%", 0.05), ("auto", "auto")):
        forest = IsolationForest(n_estimators=baseline.TREES, contamination=contamination, random_state=3).fit(data)
        np.testing.assert_array_equal(baseline.RULES[rule](scores), forest.predict(data) == -1)


def test_a_limit_counts_artifacts_hidden_regions_and_the_rest():
    rows = [{"artifacts": np.array([700, 450]), "regions": np.array([620]), "others": np.array([610, 480])},
            {"artifacts": np.array([650]), "regions": np.array([], dtype=int), "others": np.array([500])}]
    assert baseline.at_limit(rows, 600) == {"caught": 2, "thrown": 2, "regions": 1}
    assert baseline.at_limit(rows, 1000) == {"caught": 0, "thrown": 0, "regions": 0}
    assert baseline.needed_limit(rows, 2) == 649 and baseline.needed_limit(rows, 4) is None


def test_the_baseline_gets_the_same_scans_as_the_checks(monkeypatch):
    monkeypatch.setattr(baseline, "LIMIT", 600)
    rows = baseline.trial(("spread", 100))
    with (baseline.ROOT / "results" / "threshold.csv").open(newline="") as handle:
        known = next(r for r in csv.DictReader(handle) if (r["z"], r["strategy"], r["seed"]) == ("3.0", "spread", "100"))
    for row in rows:
        assert len(row["artifacts"].split()) == int(known["injected"])
        assert row["plain_error"] == pytest.approx(float(known["plain_error"]), rel=1e-3)
    assert [row["input"] for row in rows] == list(baseline.INPUTS)


def test_throwing_nothing_away_leaves_the_map_as_it_was():
    scan = baseline.plain_scan("spread", 100)
    assert baseline.map_error(scan, np.ones(50, bool)) == pytest.approx(scan.run.rmse[-1] / scan.run.truth.std(), rel=1e-6)
    assert baseline.map_error(scan, np.array([k.kind is None for k in scan.readings])) != pytest.approx(baseline.map_error(scan, np.ones(50, bool)), rel=1e-6)
    masks = threshold_sweep.sample()[3]
    assert [r.region for r in scan.readings] == [any(m[r.pixel] for m in masks.values()) and r.kind is None for r in scan.readings]


def test_every_row_also_holds_the_two_references_and_where_real_readings_were_lost():
    scan, row = baseline.plain_scan("random", 100), baseline.trial(("random", 100))[0]
    flagged = [novelty.check_shape(r.curve) is not None for r in scan.readings]
    assert row["caught_shape"] == sum(f and r.kind is not None for f, r in zip(flagged, scan.readings))
    assert row["thrown_shape"] == sum(f and r.kind is None for f, r in zip(flagged, scan.readings))
    assert row["error_shape"] == pytest.approx(baseline.map_error(scan, ~np.array(flagged)))
    assert row["error_perfect"] == pytest.approx(baseline.map_error(scan, np.array([r.kind is None for r in scan.readings])))
    assert len(row["lost_pixels"].split()) == row["thrown_limit"]


@pytest.fixture(scope="module")
def rows():
    return baseline.load()


def test_the_saved_setting_is_the_one_the_first_seeds_choose(rows):
    assert baseline.choose(rows) == (baseline.CHOSEN, baseline.LIMIT)


def test_the_saved_counts_agree_with_the_saved_scores(rows):
    fresh = [r for r in rows if r["input"] == baseline.CHOSEN and int(r["seed"]) in threshold_sweep.FRESH_SEEDS]
    assert len(fresh) == 400
    assert baseline.at_limit(fresh, baseline.LIMIT) == {
        "caught": sum(int(r["caught_limit"]) for r in fresh), "thrown": sum(int(r["thrown_limit"]) for r in fresh),
        "regions": sum(int(r["thrown_regions_limit"]) for r in fresh)}


def test_the_figure_shows_both_of_our_points_and_one_line_per_input(rows):
    import matplotlib.pyplot as plt

    fresh = [r for r in rows if int(r["seed"]) in threshold_sweep.FRESH_SEEDS]
    fig = baseline.figure(fresh, {"caught": 990, "thrown": 3})
    ax, = fig.axes
    points = {tuple(np.round(p, 6)) for c in ax.collections for p in c.get_offsets().tolist()}
    assert (3, round(100 * 990 / 1076, 6)) in points and len(ax.lines) == len(baseline.SHOWN)
    for line, name in zip(ax.lines, baseline.SHOWN):
        assert list(line.get_ydata()) == sorted(line.get_ydata()), name  # throwing more away never catches less
    plt.close(fig)


def test_both_result_files_come_from_the_same_scans(rows):
    """With other package versions a few scans choose other pixels; then the two methods would not see the same data."""
    checked = {(r["strategy"], r["seed"]): float(r["plain_error"]) for r in baseline.report_threshold.load() if float(r["z"]) == 3.0}
    forest = {(r["strategy"], r["seed"]): float(r["plain_error"]) for r in rows if r["input"] == baseline.CHOSEN}
    assert forest.keys() == checked.keys()
    assert max(abs(forest[key] - checked[key]) for key in checked) < 1e-6


def test_only_lost_contact_changes_the_mapped_number_a_lot():
    spread, change = baseline.artifact_sizes()
    assert set(change) == set(novelty.ARTIFACT_KINDS)
    assert change["lost contact"] > 1 > spread > max(change["spike"], change["noise burst"])
