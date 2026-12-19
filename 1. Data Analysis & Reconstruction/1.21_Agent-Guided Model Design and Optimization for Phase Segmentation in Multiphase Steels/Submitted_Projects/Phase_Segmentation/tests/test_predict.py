"""T13: loading a trained model, predicting, and packing weights for a release. CPU only."""

import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from mh3.config import B0_CONFIG, validate_config
from mh3.predict import colourise, load_model, phase_fractions, predict
from mh3.train import build_model

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(REPO, "data", "sample")


@pytest.fixture
def model_dir(tmp_path):
    """A model folder as train.py leaves it: weights.pt + config.json (random weights)."""
    cfg = validate_config({"encoder": "resnet18"})
    torch.manual_seed(0)
    torch.save(build_model(cfg, pretrained=False).state_dict(), tmp_path / "weights.pt")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path


def test_load_model_restores_the_saved_weights(model_dir):
    model, cfg = load_model(model_dir)
    saved = torch.load(model_dir / "weights.pt", weights_only=True)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, saved[name]), name
    assert cfg["encoder"] == "resnet18" and not model.training


def test_load_model_fills_missing_settings_from_b0(tmp_path):
    cfg = validate_config({"encoder": "resnet18"})
    torch.save(build_model(cfg, pretrained=False).state_dict(), tmp_path / "weights.pt")
    (tmp_path / "config.json").write_text(json.dumps({"encoder": "resnet18"}))
    _, loaded = load_model(tmp_path)
    assert loaded["arch"] == B0_CONFIG["arch"]


@pytest.mark.parametrize("shape", [(512, 512), (300, 317), (64, 96)])
def test_predict_keeps_the_input_size(model_dir, shape):
    model, cfg = load_model(model_dir)
    image = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    labels = predict(model, cfg, image)
    assert labels.shape == shape and labels.dtype == np.uint8
    assert set(np.unique(labels).tolist()) <= {0, 1}


def test_predict_accepts_paths_pil_and_rgb(model_dir):
    model, cfg = load_model(model_dir)
    path = os.path.join(SAMPLE, "images", "69.png")
    gray = np.asarray(Image.open(path))
    rgb = np.stack([gray] * 3, -1)
    a = predict(model, cfg, path)
    assert np.array_equal(a, predict(model, cfg, Image.open(path)))
    assert np.array_equal(a, predict(model, cfg, rgb))


def test_predict_applies_closing_from_the_config(model_dir):
    model, cfg = load_model(model_dir)
    image = np.asarray(Image.open(os.path.join(SAMPLE, "images", "18.png")))
    plain = predict(model, {**cfg, "postprocess": "none"}, image)
    closed = predict(model, {**cfg, "postprocess": "closing"}, image)
    # closing only ever adds martensite (dilate, then erode)
    assert closed.sum() >= plain.sum() and np.all(closed[plain == 1] == 1)


def test_phase_fractions_and_colours():
    labels = np.zeros((4, 5), np.uint8)
    labels[:1] = 1
    frac = phase_fractions(labels)
    assert frac == {"ferrite": 0.75, "martensite": 0.25}  # 1 of 4 rows
    rgb = colourise(labels)
    assert rgb.shape == (4, 5, 3) and tuple(rgb[0, 0]) == (20, 190, 184) and tuple(rgb[3, 0]) == (62, 38, 168)


def test_sample_fields_are_valid():
    for sid in ("101", "69", "18"):
        image = np.asarray(Image.open(os.path.join(SAMPLE, "images", f"{sid}.png")))
        mask = np.asarray(Image.open(os.path.join(SAMPLE, "masks", f"{sid}.png")))
        assert image.shape == mask.shape == (512, 512)
        assert set(np.unique(mask).tolist()) <= {0, 1, 255}


def test_predict_cli_writes_maps_and_fractions(model_dir, tmp_path):
    out = tmp_path / "pred"
    images = [os.path.join(SAMPLE, "images", f"{s}.png") for s in ("101", "18")]
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "predict.py"), "--model", str(model_dir),
                    "--out", str(out), *images], check=True, capture_output=True)
    assert sorted(os.listdir(out)) == ["101_labels.png", "101_phases.png", "18_labels.png", "18_phases.png",
                                       "fractions.csv"]
    assert (out / "fractions.csv").read_text().startswith("image,martensite_fraction,ferrite_fraction")


def test_package_weights_bundle(model_dir, tmp_path):
    run = model_dir
    (run / "scores_val.json").write_text(json.dumps({"iou_martensite": 0.8, "iou_ferrite": 0.9, "miou": 0.85,
                                                     "frac_mae_pp": 1.4, "frac_err_pp": -0.1, "n_images": 20}))
    (run / "train_meta.json").write_text(json.dumps({"epochs": 3, "gpu_seconds": 12.0, "device": "cpu"}))
    (run / "job.json").write_text(json.dumps({"track": "B0", "seed": 0,
                                              "split_path": "/home/someone/repo/data/splits/split_v2.json"}))
    out = tmp_path / "bundle"
    out.mkdir()
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "package_weights.py"), "--run", str(run),
                    "--name", "demo-model", "--out", str(out)], check=True, capture_output=True)
    with zipfile.ZipFile(out / "demo-model.zip") as z:
        names = sorted(z.namelist())
        card = z.read("demo-model/MODEL.md").decode()
    assert names == sorted(f"demo-model/{f}" for f in ["weights.pt", "config.json", "scores_val.json",
                                                       "train_meta.json", "MODEL.md", "SHA256SUMS"])
    assert "/home/" not in card and "split_v2.json" in card and "0.8000" in card
    # the unpacked bundle loads like a run folder
    model, _ = load_model(out / "demo-model")
    assert not model.training
