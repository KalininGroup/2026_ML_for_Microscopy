# Author: William W. Hyatt II

"""Test the training workflow with synthetic retraction curves."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from afm_contact.inference import predictor
from training import fit


SAMPLES = np.arange(1, 307)


def test_train_and_load_all_weights(tmp_path):
    """Train the models on four curves and check that the saved weights load correctly."""
    folder, source, out = tmp_path/"labeled", tmp_path/"raw.npy", tmp_path/"models"
    folder.mkdir()
    marks = np.array([100, 124, 150, 180])
    f = np.abs(SAMPLES - marks[:, None]) / 20
    data = pd.DataFrame({
        "curve_id": np.repeat(np.arange(1, 5), 306),
        "point_index": np.tile(SAMPLES, 4),
        "x_nm": np.tile(650 - 2*SAMPLES, 4),
        "force_nN": f.ravel(),
        "state": (np.sign(SAMPLES - marks[:, None]) + 1).ravel(),
    })
    data.to_csv(folder/"annotated_retract_force_curves_a.csv", index=False)
    data["state"] = (np.sign(SAMPLES - marks[:, None] - 2) + 1).ravel()
    data.to_csv(folder/"annotated_retract_force_curves_b.csv", index=False)
    np.save(source, f + 0.25)
    options = ["--data", str(folder), "--raw", str(source), "--out", str(out), "--device", "cpu"]
    before = torch.get_num_threads()
    try:
        fit.main(options)
        result = predictor(out, method="adaptive")(f)
        assert result.predicted_point.equals(result.adaptive_point)
        assert result[["xgb", "cnn", "pretrained", "adaptive_point"]].isin(range(1,307)).all().all()
        settings = json.loads((out/"training.json").read_text())
        assert settings["annotations"] == 8 and settings["supervised_curves"] == 4
        assert settings["raw_curves"] == 4 and settings["ssl_steps_per_seed"] == 1
        for seed in (801, 802, 803):
            log = settings["history"][f"unet_{seed}"]
            assert len(log) == 21 and log[0]["stage"] == "pretrain"
            assert log[-1]["stage"] == "finetune" and log[-1]["step"] == 20
        checksum = (out/"sha256.json").read_bytes()
        with pytest.raises(SystemExit):
            fit.main(options)
        assert (out/"sha256.json").read_bytes() == checksum
    finally:
        torch.set_num_threads(before)


def test_shuffled_pass_includes_last_batch(tmp_path):
    """Check that shuffling keeps every curve, including the last partial batch."""
    matrix = SAMPLES + 1000*np.arange(257)[:, None]
    path = tmp_path/"raw.npy"
    np.save(path, matrix.astype(float))
    raw = fit.raw_matrix(path, np.array([SAMPLES / 10]))
    assert isinstance(raw, np.memmap) and not raw.flags.writeable
    batches = list(fit.raw_batches(raw, 801))
    assert [len(chunk) for chunk in batches] == [128, 128, 1]
    assert all(chunk.dtype == np.float32 for chunk in batches)
    rows = np.vstack(batches)
    np.testing.assert_array_equal(rows[np.argsort(rows[:, 0])], matrix)
    np.testing.assert_array_equal(rows, np.vstack(list(fit.raw_batches(raw, 801))))
    assert not np.array_equal(rows, np.vstack(list(fit.raw_batches(raw, 802))))


@pytest.mark.parametrize("raw, error", [
    (np.zeros((1, 306), dtype=np.int16), "floating"),
    (np.zeros((1, 305)), "floating"),
    (np.full((1, 306), np.nan), "finite"),
    (np.ones((1, 306)), "nonflat"),
    (SAMPLES[None, :].astype(np.float32), "supervised"),
])
def test_reject_invalid_or_overlapping_raw(tmp_path, raw, error):
    """Check that pretraining rejects invalid curves and curves used for fine-tuning."""
    path = tmp_path/"raw.npy"
    np.save(path, raw)
    with pytest.raises(ValueError, match=error):
        fit.raw_matrix(path, SAMPLES[None, :])
