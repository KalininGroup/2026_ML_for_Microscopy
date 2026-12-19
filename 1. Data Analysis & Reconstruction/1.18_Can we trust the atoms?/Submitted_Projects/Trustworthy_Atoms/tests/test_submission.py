import csv
import json

from atoms_challenge.cli import main


def test_offline_submission_exports_complete_rescorable_predictions(tmp_path):
    dataset = tmp_path / "demo"
    output = tmp_path / "submission"
    main(["demo", "--out", str(dataset)])
    main(["submission", "--data", str(dataset), "--out", str(output)])
    with (dataset / "manifest.csv").open() as stream:
        images = {row["image_id"] for row in csv.DictReader(stream) if row["split"] == "test"}
    with (output / "predictions.csv").open() as stream:
        assert {row["image_id"] for row in csv.DictReader(stream)} == images
    refined = json.loads((output / "refined" / "summary.json").read_text())
    assert refined["methods"]["raw_refined"]["all_images"]["n_images"] == len(images)
    for artifact in ("worst_refined_image.png", "baseline/predictions.csv", "refined/selective.csv",
                     "stress/risk_coverage.csv", "paired_columns.csv"):
        assert (output / artifact).stat().st_size > 0
    report = (output / "index.html").read_text()
    assert "NON-SCIENTIFIC DEMO FIXTURE" in report
    assert "Raw" in report and "refined/selective.csv" in report


def test_manifest_rejects_duplicate_image_ids_before_scoring(tmp_path):
    import pytest

    from atoms_challenge.data import read_manifest

    main(["demo", "--out", str(tmp_path / "demo")])
    dataset = tmp_path / "demo"
    manifest = dataset / "manifest.csv"
    first_row = manifest.read_text().splitlines()[1]
    with manifest.open("a") as stream:
        stream.write(first_row + "\n")
    with pytest.raises(ValueError, match="Duplicate manifest image ID"):
        read_manifest(dataset)


def test_failed_preparation_can_retry_with_original_sample(tmp_path):
    import numpy as np
    import pytest

    from atoms_challenge.data import read_manifest, save_dataset

    sample = dict(image_id="first", group_id="scene", split="test", domain="test",
                  noise_level="", pixel_size_nm="", source="fixture",
                  image=np.zeros((8, 8)), xy=[[2, 2]])
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="outside image bounds"):
        save_dataset([sample, {**sample, "image_id": "invalid", "xy": [[9, 9]]}], output, {})
    assert not output.exists()
    save_dataset([sample], output, {})
    assert read_manifest(output)[0]["image_id"] == "first"


def test_invalid_predictions_schema_has_actionable_error(tmp_path):
    import pytest

    dataset = tmp_path / "demo"
    main(["demo", "--out", str(dataset)])
    predictions = tmp_path / "broken.csv"
    predictions.write_text("frame,x,y\n")
    with pytest.raises(ValueError, match="Predictions CSV requires image_id"):
        main(["evaluate", "--data", str(dataset), "--predictions", str(predictions)])
