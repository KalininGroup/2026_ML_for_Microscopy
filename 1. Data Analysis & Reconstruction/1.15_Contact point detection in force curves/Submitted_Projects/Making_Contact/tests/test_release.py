# Author: William W. Hyatt II

"""Test the trained models on the example curves."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

import afm_contact
from afm_contact import inference as api
from afm_contact.curves import read_csv

EXAMPLE = Path(__file__).resolve().parents[1]/"examples"/"retractions.csv"


def test_reference_demo_and_review(tmp_path):
    """Check the predicted contacts, states and review flags for the six example curves."""
    out, states, queue, report = [tmp_path/n for n in ("calls.csv", "states.csv", "queue.csv", "report.html")]
    api.main([str(EXAMPLE), "--out", str(out), "--states", str(states),
              "--review-out", str(queue), "--report", str(report), "--batch-size", "2"])
    calls = pd.read_csv(out)
    assert calls.predicted_point.tolist() == [138, 135, 91, 173, 125, 139]
    assert calls.predicted_point.equals(calls.xgb)
    assert calls.review.equals((calls.xgb - calls.pretrained).abs() > 10)
    np.testing.assert_array_equal(calls.gap_samples, abs(calls.xgb - calls.pretrained))
    np.testing.assert_array_equal(calls.ensemble_review, (calls.spread > 10) | (calls.neural_span > 10))
    assert pd.read_csv(queue).curve_id.tolist() == [5, 6]
    assert "AFM contact review" in report.read_text(encoding="utf-8")
    labels = pd.read_csv(states)
    assert labels.groupby("curve_id").size().eq(306).all()
    np.testing.assert_array_equal(labels.loc[labels.state == 1, "point_index"], calls.predicted_point)
    assert (labels.groupby("curve_id").state.diff().dropna() >= 0).all()
    original = hashlib.sha256(out.read_bytes()).digest()
    with pytest.raises(SystemExit):
        api.main([str(EXAMPLE), "--out", str(out)])
    assert original == hashlib.sha256(out.read_bytes()).digest()


def test_adaptive_python_and_cli(tmp_path):
    """Compare adaptive predictions from Python and the command line."""
    force = read_csv(EXAMPLE).force
    pred = afm_contact.predictor(method="adaptive")(force)
    assert pred.predicted_point.equals(pred.adaptive_point)
    assert pred.switch.equals(pred.xgb != pred.predicted_point)
    assert pred.switch.any() and (~pred.switch).any()
    source, out = tmp_path/"x.npy", tmp_path/"y.csv"
    np.save(source, force)
    api.main([str(source), "--out", str(out), "--method", "adaptive"])
    calls = pd.read_csv(out)
    np.testing.assert_array_equal(calls.predicted_point, pred.predicted_point)
    assert calls.predicted_x_nm.isna().all()


def test_checksum_error_precedes_load(tmp_path):
    """Check that a modified weights file fails verification before loading."""
    folder = tmp_path/"weights"
    shutil.copytree(api.MODELS, folder)
    with (folder/"cnn.pt").open("ab") as f:
        f.write(b"unexpected")
    with pytest.raises(ValueError, match="checksum"):
        afm_contact.predictor(models=folder)


def test_report_keeps_all_flagged_and_automatic_rows_across_batches(tmp_path):
    """Check that the report includes every curve across multiple batches."""
    source, out, report = tmp_path/"force.npy", tmp_path/"calls.csv", tmp_path/"report.html"
    example = read_csv(EXAMPLE).force
    signals = np.vstack([np.tile(example[5], (205, 1)), example]).astype(np.float32)
    np.save(source, signals)
    api.main([str(source), "--out", str(out), "--report", str(report), "--batch-size", "73"])
    html = report.read_text(encoding="utf-8")
    records = json.loads(html.split('<script type="application/json" id="curves">')[1].split("</script>")[0])
    ids = [r["trace_id"] for r in records]
    assert sorted(ids) == list(range(1, 212))
    assert sum(r["review"] for r in records) > 200
    assert any(not r["review"] for r in records)
    assert records == sorted(records, key=lambda r: (not r["review"], -r["gap_samples"], r["trace_id"]))
    by_trace = sorted(records, key=lambda r: r["trace_id"])
    assert all(r["x"] is None and r["prediction"]["predicted_x_nm"] == "" for r in records)
    np.testing.assert_array_equal([r["force"] for r in by_trace], signals)
    with out.open(encoding="utf-8", newline="") as f:
        assert [r["prediction"] for r in by_trace] == list(csv.DictReader(f))
    assert not (tmp_path/"report.html.afmdata").exists()


def test_report_preserves_identifiers_and_original_prediction_text(tmp_path):
    """Check that curve IDs and prediction values match the original CSV."""
    source, out, report = tmp_path/"scan,edited.csv", tmp_path/"calls.csv", tmp_path/"review.html"
    df = pd.read_csv(EXAMPLE)
    df["curve_id"] += 2**60
    df["pixel_index"] = 'pixel, "quoted"\nline'
    df.to_csv(source, index=False)
    api.main([str(source), "--out", str(out), "--report", str(report), "--batch-size", "2",
              "--method", "adaptive", "--review-policy", "strict"])
    html = report.read_text(encoding="utf-8")
    records = json.loads(html.split('<script type="application/json" id="curves">')[1].split("</script>")[0])
    by_trace = sorted(records, key=lambda r: r["trace_id"])
    with out.open(encoding="utf-8", newline="") as f:
        assert [r["prediction"] for r in by_trace] == list(csv.DictReader(f))
    assert by_trace[0]["curve_id"] == str(2**60 + 1)
    assert by_trace[0]["prediction"]["pixel_index"] == 'pixel, "quoted"\nline'


def test_duplicate_paths_do_not_create_partial_files(tmp_path):
    """Check that using the same output path twice leaves no partial files."""
    out = tmp_path/"same.csv"
    with pytest.raises(SystemExit):
        api.main([str(EXAMPLE), "--out", str(out), "--review-out", str(out)])
    assert not out.exists()
