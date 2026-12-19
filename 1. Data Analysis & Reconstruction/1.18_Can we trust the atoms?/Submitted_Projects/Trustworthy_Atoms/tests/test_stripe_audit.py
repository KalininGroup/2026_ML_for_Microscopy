import numpy as np
from scipy.ndimage import gaussian_filter

from atoms_challenge.stripe_audit import correct_line_offsets


def test_removes_row_offsets_without_transposing_the_image():
    rng = np.random.default_rng(64)
    clean = gaussian_filter(rng.normal(size=(88, 72)), 2)
    offsets = 0.4 * (-1.0) ** np.arange(clean.shape[0])
    striped = clean + offsets[:, None]
    corrected, axis = correct_line_offsets(striped)
    assert axis == "rows"
    assert corrected.shape == clean.shape
    assert np.mean((corrected - clean) ** 2) < 0.05 * np.mean((striped - clean) ** 2)


def test_constant_frame_is_left_alone():
    image = np.full((32, 32), 4.0)
    corrected, axis = correct_line_offsets(image)
    assert axis == "none"
    np.testing.assert_array_equal(corrected, image)


def test_column_correction_matches_transposed_row_correction():
    rng = np.random.default_rng(70)
    image = gaussian_filter(rng.normal(size=(80, 72)), 2)
    image += 0.35 * ((-1.0) ** np.arange(image.shape[1]))[None, :]
    columns, axis = correct_line_offsets(image)
    rows, transposed_axis = correct_line_offsets(image.T)
    assert (axis, transposed_axis) == ("columns", "rows")
    np.testing.assert_allclose(columns, rows.T)


def test_stripe_export_round_trips_through_official_evaluator(tmp_path):
    import csv
    from pathlib import Path

    from atoms_challenge.prepare import demo
    from atoms_challenge.run import evaluate
    from atoms_challenge.stripe_audit import evaluate_correction

    dataset = demo(tmp_path / "dataset")
    model = Path(__file__).parents[1] / "results/transfer-quality-model.json"
    out = tmp_path / "audit"
    evaluate_correction(dataset, model, out)
    summary = evaluate(dataset, out / "predictions.csv", tmp_path / "rescored")
    actual = summary["methods"]["participant"]["all_images"]
    with (out / "detection.csv").open(newline="") as stream:
        expected = next(
            row for row in csv.DictReader(stream)
            if row["method"] == "stripe_aware" and row["condition"] == "all"
        )
    for key in ("n_images", "tp", "fp", "fn", "f1", "mean_error_px"):
        assert actual[key] == float(expected[key])
    with (out / "risk_coverage.csv").open(newline="") as stream:
        coverage = list(csv.DictReader(stream))
    assert {row["ranking"] for row in coverage} == {"predicted_quality", "random"}
    for row in coverage:
        assert int(row["best_possible_failures"]) <= float(row["accepted_failures"])
