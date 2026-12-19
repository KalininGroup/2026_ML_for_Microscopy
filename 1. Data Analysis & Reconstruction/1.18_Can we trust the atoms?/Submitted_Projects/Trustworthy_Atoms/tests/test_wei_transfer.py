import csv
import json
from pathlib import Path

import numpy as np
import pytest

from atoms_challenge.data import save_dataset
from atoms_challenge.run import evaluate
from atoms_challenge.wei_transfer import calibration_band, exploratory_detectors, run


def test_transfer_export_threshold_scope_and_official_score(tmp_path):
    yy, xx = np.mgrid[:48, :48]
    point = [22., 25.]
    image = np.exp(-((xx - point[0])**2 + (yy - point[1])**2) / 5)
    dataset = save_dataset([{
        "image_id": "wei-test", "file": "", "group_id": "wei-test-group", "split": "test",
        "domain": "experimental", "noise_level": "original", "pixel_size_nm": .015,
        "source": "fixture", "image": image, "xy": [point],
    }], tmp_path / "prepared", {
        "source": "https://doi.org/10.18126/E73H-3W6N", "image_key": "/raw",
        "records": {"wei-test": {"material": "fixture"}},
    })
    results = Path(__file__).parents[1] / "results"
    out = tmp_path / "evaluation"
    run(dataset, results / "transfer-quality-model.json", results / "operating-point-policy.json", out, exploratory=True)
    with (out / "threshold.csv").open(newline="") as stream:
        counts, = csv.DictReader(stream)
    assert counts["views"] == "1"
    assert counts["operationally_accepted"] == "0"
    summary = evaluate(dataset, out / "predictions.csv", tmp_path / "scored", method="gaussian_ranked")
    assert summary["methods"]["gaussian_ranked"]["all_images"]["tp"] == 1
    with (out / "detection.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert any(row["stratum"] == "material" and row["value"] == "fixture" for row in rows)
    broken = tmp_path / "wrong_policy.json"
    policy = json.loads((results / "operating-point-policy.json").read_text())
    policy["model_sha256"] = "wrong"
    broken.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="does not match"):
        run(dataset, results / "transfer-quality-model.json", broken, tmp_path / "wrong")


@pytest.mark.parametrize("scale", [None, .003, .01, .02, .10])
def test_exploratory_detector_keeps_the_input_coordinate_grid(scale):
    image = np.zeros((35, 40))
    image[13, 19] = 100
    for xy, score in exploratory_detectors(image, scale).values():
        assert score is None
        assert np.isfinite(xy).all()
        assert np.all((0 <= xy[:, 0]) & (xy[:, 0] < image.shape[1]))
        assert np.all((0 <= xy[:, 1]) & (xy[:, 1] < image.shape[0]))
    assert calibration_band(scale)


def test_invalid_physical_calibration_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        exploratory_detectors(np.zeros((32, 32)), 0)
