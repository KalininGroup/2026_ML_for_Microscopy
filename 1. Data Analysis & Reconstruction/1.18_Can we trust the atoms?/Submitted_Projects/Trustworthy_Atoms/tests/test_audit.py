import csv
import json
from pathlib import Path

import numpy as np
import pytest

from atoms_challenge.audit import (
    QUALITY_FEATURES,
    crossfit_quality,
    quality_matrix,
    risk_table,
    score_quality,
    train_for_transfer,
)


def test_crossfit_excludes_all_labels_from_scored_scene():
    rows = [
        {
            **dict.fromkeys(QUALITY_FEATURES, value),
            "group_id": scene,
            "f1": value,
            "gaussian_f1": 1 - value,
        }
        for scene, values in (("a", (0.3, 0.5)), ("b", (0.1, 0.8)), ("c", (0.2, 0.9)))
        for value in values
    ]
    objectives = ("f1", "gaussian_f1")
    original = crossfit_quality(rows, objectives)
    for row in rows[:2]:
        row.update(f1=1.0, gaussian_f1=0.0)
    updated = crossfit_quality(rows, objectives)

    np.testing.assert_allclose(original[:2], updated[:2])
    assert not np.allclose(original[2:], updated[2:])


def test_risk_table_compares_rankings_at_identical_coverage():
    rows = [
        {"image_id": "pass", "f1": 0.8, "agreement": 1, "prominence": 0},
        {"image_id": "fail", "f1": 0.79, "agreement": 0, "prominence": 1},
    ]
    agreement, prominence, random = risk_table(rows)[:3]
    assert [row["accepted"] for row in (agreement, prominence, random)] == [1, 1, 1]
    assert [row["accepted_failures"] for row in (agreement, prominence, random)] == [0, 1, 0.5]


def test_transfer_scores_unlabeled_scenes_and_rejects_overlap():
    training = [
        {**dict.fromkeys(QUALITY_FEATURES, str(value)),
         "group_id": group, "f1": str(value), "gaussian_f1": str(1 - value)}
        for group, value in (("train-a", 0.3), ("train-b", 0.7))
    ]
    evaluation = [{**dict.fromkeys(QUALITY_FEATURES, 0.6), "group_id": "unseen"}]
    scores, model = train_for_transfer(training, evaluation)
    assert scores.shape == (1, 2)
    np.testing.assert_allclose(scores, score_quality(quality_matrix(evaluation), model))
    evaluation[0]["group_id"] = "train-b"
    with pytest.raises(ValueError, match="overlapping"):
        train_for_transfer(training, evaluation)


def test_saved_model_inference_matches_exported_predictions(tmp_path):
    from atoms_challenge.audit import infer_quality, load_quality_model, run
    from atoms_challenge.data import read_manifest, read_sample
    from atoms_challenge.prepare import demo
    from atoms_challenge.run import evaluate

    dataset = demo(tmp_path / "demo")
    training = tmp_path / "training.csv"
    with training.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*QUALITY_FEATURES, "group_id", "f1", "gaussian_f1"])
        writer.writeheader()
        for index, value in enumerate((0.3, 0.7)):
            writer.writerow({
                **dict.fromkeys(QUALITY_FEATURES, value), "group_id": f"external-{index}",
                "f1": value, "gaussian_f1": 1 - value,
            })
    out = tmp_path / "report"
    run(dataset, out, training_rows=training)
    model = load_quality_model(out / "quality_model.json")
    with (out / "adaptive_predictions.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    for entry in read_manifest(dataset, "test"):
        image, _ = read_sample(dataset, entry)
        xy, _, confidence = infer_quality(image, model)
        rows = [row for row in predictions if row["image_id"] == entry["image_id"]]
        expected = np.asarray([[float(r["x"]), float(r["y"])] for r in rows if r["x"]]).reshape(-1, 2)
        np.testing.assert_allclose(xy, expected)
        assert all(float(row["image_confidence"]) == pytest.approx(confidence) for row in rows)
    results = evaluate(dataset, out / "adaptive_predictions.csv", tmp_path / "scored")
    assert results["methods"]["participant"]["all_images"]["n_images"] == 12


@pytest.mark.parametrize("shape", [(1, 1), (12, 12)])
def test_empty_detection_has_zero_confidence(shape):
    from atoms_challenge.audit import infer_quality, load_quality_model

    model = load_quality_model(Path(__file__).parents[1] / "results/transfer-quality-model.json")
    xy, _, confidence = infer_quality(np.full(shape, 9.0), model)
    assert xy.shape == (0, 2)
    assert confidence == 0


def test_bad_inputs_and_corrupt_model_are_rejected(tmp_path):
    from atoms_challenge.audit import load_quality_model
    from atoms_challenge.baseline import predict

    for image in (np.empty((0, 3)), np.array([[np.inf]]), np.zeros((2, 2, 1))):
        with pytest.raises(ValueError, match="non-empty, finite 2D"):
            predict(image)
    for sigma in (np.nan, np.inf, -1):
        with pytest.raises(ValueError, match="sigma"):
            predict(np.zeros((2, 2)), sigma=sigma)
    with np.errstate(over="raise", invalid="raise"):
        assert np.isfinite(predict([[1e308, -1e308]])["processed"]).all()
    original = Path(__file__).parents[1] / "results/transfer-quality-model.json"
    payload = json.loads(original.read_text())
    payload["parameters"]["scale"][0] = 0
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="scales must be positive"):
        load_quality_model(broken)


def test_identical_source_under_another_id_is_detected():
    from atoms_challenge.audit import source_digest

    image = np.arange(12.0).reshape(3, 4)
    fingerprint = source_digest(image)
    assert source_digest(np.asfortranarray(image)) == fingerprint
    assert source_digest(image.reshape(4, 3)) != fingerprint
    row = {**dict.fromkeys(QUALITY_FEATURES, 0.6), "f1": 0.5, "gaussian_f1": 0.7}
    a = {**row, "group_id": "a", "source_sha256": fingerprint}
    b = {**row, "group_id": "b", "source_sha256": source_digest(image + 1)}
    renamed = {**a, "group_id": "renamed"}
    with pytest.raises(ValueError, match="identical source pixels"):
        train_for_transfer([a, b], [renamed])
    with pytest.raises(ValueError, match="different scene groups"):
        crossfit_quality([a, renamed])


def test_candidate_order_survives_score_saturation():
    from atoms_challenge.audit import choose_candidate

    xy = np.array([[1.0, 1.0]])
    assert choose_candidate((xy, xy), (1.01, 1.1)) == (1, 1.0)
    assert choose_candidate((xy, xy), (-0.2, -0.1)) == (1, 0.0)


@pytest.mark.parametrize("defect", ["feature_order", "target_order", "weight_shape", "nonfinite"])
def test_quality_model_schema_rejects_incompatible_artifacts(tmp_path, defect):
    from atoms_challenge.audit import load_quality_model

    source = Path(__file__).parents[1] / "results/transfer-quality-model.json"
    artifact = json.loads(source.read_text())
    if defect == "feature_order":
        artifact["features"].reverse()
    elif defect == "target_order":
        artifact["targets"].reverse()
    elif defect == "weight_shape":
        artifact["parameters"]["weights"].pop()
    else:
        artifact["parameters"]["intercept"][0] = float("nan")
    path = tmp_path / "model.json"
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError):
        load_quality_model(path)


def test_fixed_gaussian_uses_identical_coordinates_with_a_learned_score():
    from atoms_challenge.audit import infer_quality, load_quality_model
    from atoms_challenge.baseline import predict

    model = load_quality_model(Path(__file__).parents[1] / "results/transfer-quality-model.json")
    rng = np.random.default_rng(116)
    image = rng.normal(size=(64, 64))
    xy, method, score = infer_quality(image, model, detector="gaussian")
    np.testing.assert_array_equal(xy, predict(image, sigma=1.0)["xy"])
    assert method == "gaussian"
    assert 0 <= score <= 1
    with pytest.raises(ValueError, match="Unknown detector"):
        infer_quality(image, model, detector="unknown")


def test_stress_original_preserves_intensity_grid():
    from atoms_challenge.audit import stress_views

    image = np.arange(64, dtype=float).reshape(8, 8) * 3 + 10
    condition, original = next(stress_views(image, seed=2))
    assert condition == "original"
    np.testing.assert_array_equal(original, image)
