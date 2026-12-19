"""Exercise the local DLBlend workflow with synthetic images and test reconstructions."""

import json
import socket
import sys

import numpy as np
import pytest

from examples import strongweight
from tests.helpers import assert_masked_prediction, write_cutoff_source
from trustfill import data, dlblend, workflow
from trustfill.__main__ import main
from trustfill.adapters import make_input
from trustfill.api import MASKS, Case, Prediction
from trustfill.storage import checksum, save_json


@pytest.mark.parametrize("dataset", ["afm_height", "stem"])
def test_strongweight_uses_visible_pixels_and_fixed_panel(dataset):
    truth = np.random.default_rng(42).normal(size=(40, 42)).astype(np.float32)
    holdout = np.zeros_like(truth, dtype=bool)
    holdout[29:] = True
    case = Case("a", dataset, "b", "c", 2, "cutoff", 0, 76, truth, holdout)
    x = make_input(case, {}, dlblend.SEED)
    result = assert_masked_prediction(
        strongweight.build(),
        x,
        hidden=-1e12,
        metadata_keys=("weights", "gram", "checks"),
    )
    weights = result.metadata["weights"]
    wanted = {"biharmonic", "harmonic", "nlm"}
    if dataset == "stem":
        wanted.add("fourier")
    assert set(weights) == wanted
    assert min(weights.values()) >= 0 and sum(weights.values()) == pytest.approx(1.0)


def test_mask_fit_chooses_member_per_mask():
    rng = np.random.default_rng(9)
    truth = rng.normal(size=(12, 14)).astype(np.float32)
    holdout = np.zeros_like(truth, dtype=bool)
    holdout[1:8, 3:6] = True
    cases = [
        Case(kind, "stem", "image", "group", 0, kind, 0, 12, truth, holdout)
        for kind in MASKS
    ]

    def means(case):
        preferred = MASKS.index(case.mask_kind) % len(dlblend.MEMBERS)
        offsets = np.full((len(dlblend.MEMBERS), 1, 1), 0.9, dtype=np.float32)
        offsets[preferred] = 0.01
        return case.truth + offsets

    fitted = dlblend.fit_weights(cases, means)
    assert set(fitted) == set(MASKS)
    for index, kind in enumerate(MASKS):
        shares = np.asarray(fitted[kind])
        assert (shares >= 0).all() and shares.sum() == pytest.approx(1)
        assert shares[index % len(dlblend.MEMBERS)] > 0.9


def test_prepare_fit_and_original_export_are_offline(tmp_path, monkeypatch):
    def reject_network(*_args, **_kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setattr(socket, "getaddrinfo", reject_network)
    source = tmp_path / "originals"
    write_cutoff_source(source)
    dataset, checkpoints = tmp_path / "dataset", tmp_path / "checkpoints"
    manifest = data.prepare(source, dataset, dlblend.SEED)
    _, cases = data.load(source, dataset)
    for fold in range(data.FOLDS):
        for model in workflow.NETWORKS.values():
            directory = checkpoints / model.checkpoint_name / str(fold)
            directory.mkdir(parents=True)
            path = directory / "model.pt"
            path.write_bytes(
                f"test checkpoint for {model.checkpoint_name} rotation {fold}".encode()
            )
            save_json(
                directory / "training.json",
                {
                    "seed": dlblend.SEED + fold,
                    "sha256": checksum(path),
                    "manifest": manifest,
                    "train_images": sorted(
                        {c.image_id for c in data.select(cases, "full", fold, "train")}
                    ),
                },
            )

    def reconstructor(offset):
        def predict(x):
            assert np.isnan(x.image[x.mask]).all()
            baseline = float(np.mean(x.image[~x.mask]))
            return Prediction(np.where(x.mask, baseline + offset, x.image))

        return predict

    monkeypatch.setattr(
        workflow,
        "_load_networks",
        lambda _, fold, device: [reconstructor(fold + n) for n in range(3)],
    )
    monkeypatch.setattr(workflow, "_load_strongweight", lambda: reconstructor(0.5))
    fit_dir = tmp_path / "fit"
    common = [
        "--source",
        str(source),
        "--dataset",
        str(dataset),
        "--checkpoints",
        str(checkpoints),
    ]
    monkeypatch.setattr(
        sys, "argv", ["trustfill", "fit", *common, "--output", str(fit_dir)]
    )
    main()
    fit = fit_dir / "fit.json"
    fitted = json.loads(fit.read_text())
    assert fitted["pooled_calibration"]["cases"] == len(cases)
    assert fitted["pooled_calibration"]["images"] == 25
    assert len(fitted["checkpoint_sha256"]) == data.FOLDS
    assert all(
        len(entry) == len(workflow.NETWORKS)
        for entry in fitted["checkpoint_sha256"].values()
    )
    metrics = json.loads(fit.with_name("results.json").read_text())
    assert {row["case_id"] for row in metrics["rows"]} == {
        case.case_id for case in cases
    }

    image_id = "stem_0000"
    out = tmp_path / "export"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "trustfill",
            "export",
            *common,
            "--fit",
            str(fit),
            "--output",
            str(out),
            "--image",
            image_id,
        ],
    )
    main()
    receipt = json.loads((out / "export.json").read_text())
    assert set(receipt["images"]) == {image_id}
    original = next(
        image for image in data._images(source) if image.image_id == image_id
    )
    with (
        np.load(out / "stem-full.npz", allow_pickle=False) as full,
        np.load(out / "stem-payload.npz", allow_pickle=False) as payload,
    ):
        mask = original.original_mask
        mean, std = full[f"{image_id}__mean"], full[f"{image_id}__std"]
        shares = np.mean([w["cutoff"] for w in fitted["fold_weights"].values()], axis=0)
        baseline = float(original.truth[~mask].mean())
        expected = baseline + np.asarray([2, 3, 4, 0.5]) @ shares
        np.testing.assert_allclose(mean[mask], expected)
        np.testing.assert_array_equal(mean[~mask], original.truth[~mask])
        assert np.all(std[mask] > 0) and np.all(std[~mask] == 0)
        np.testing.assert_array_equal(mean[mask], payload[f"{image_id}__mean"])
        np.testing.assert_array_equal(std[mask], payload[f"{image_id}__std"])

    path = checkpoints / "lama_s4000" / "0" / "model.pt"
    path.write_bytes(b"incorrect test checkpoint")
    with pytest.raises(ValueError, match="checkpoint hash"):
        workflow.export(
            source, dataset, checkpoints, fit, tmp_path / "bad-export", "cpu", image_id
        )
