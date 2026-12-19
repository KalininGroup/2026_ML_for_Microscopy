import json
import os

import numpy as np
import pytest
from PIL import Image

from mh3.config import B0_CONFIG
from mh3.runner import run_experiment

FAST = {"encoder": "resnet18", "crop": 256}


def run(tiny_data, config=None, **kw):
    args = dict(seed=0, data_root=tiny_data["root"], split_path=tiny_data["split"],
                results_dir=tiny_data["results"], max_epochs=1, pretrained=False,
                device="cpu", wait_gpu=False, workers=0)
    args.update(kw)
    return run_experiment({**FAST, **(config or {})}, "test", **args)


def test_one_epoch_run_on_cpu_creates_everything(tiny_data):
    res = run(tiny_data)
    assert res.status == "ok", res.error
    for name in ("config.json", "job.json", "weights.pt", "train_meta.json",
                 "scores_val.json", "result.json"):
        assert os.path.exists(os.path.join(res.run_dir, name)), name
    preds = sorted(os.listdir(os.path.join(res.run_dir, "pred_val")))
    assert preds == ["3.png", "4.png"]  # the two val ids, never the test id
    pred = np.array(Image.open(os.path.join(res.run_dir, "pred_val", "3.png")))
    assert pred.shape == (256, 256) and set(np.unique(pred)) <= {0, 1}
    assert len(os.listdir(os.path.join(res.run_dir, "error_maps_val"))) == 2
    for key in ("iou_ferrite", "iou_martensite", "miou", "precision_martensite",
                "recall_martensite", "frac_err_pp", "frac_mae_pp", "n_images", "per_image"):
        assert key in res.val
    with open(os.path.join(res.run_dir, "config.json")) as fh:
        assert json.load(fh) == {**B0_CONFIG, **FAST}


def test_every_menu_option_trains(tiny_data):
    res = run(tiny_data, {"arch": "fpn", "loss": "focal+dice", "martensite_weight": 4,
                          "augment": "flips+brightness+scale", "postprocess": "closing"})
    assert res.status == "ok", res.error


def test_crash_returns_failed_not_raise(tiny_data):
    res = run(tiny_data, data_root=os.path.join(tiny_data["root"], "does-not-exist"))
    assert res.status == "failed"
    assert res.error and "does-not-exist" in res.error
    assert res.val is None


def test_timeout_returns_failed(tiny_data):
    res = run(tiny_data, timeout_s=1, max_epochs=None, budget_s=60)
    assert res.status == "failed" and "timeout" in res.error


def test_test_split_is_refused(tiny_data):
    with pytest.raises(ValueError, match="validation split"):
        run(tiny_data, split="test")


def test_invalid_config_raises_before_any_work(tiny_data):
    with pytest.raises(ValueError):
        run(tiny_data, {"lr": 0.5})
    assert not os.path.exists(os.path.join(tiny_data["results"], "runs"))


def test_wait_for_gpu_gives_up(monkeypatch):
    from mh3 import runner
    monkeypatch.setattr(runner, "gpu_busy", lambda: True)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    lines = []
    assert runner.wait_for_gpu(poll_s=15, log=lines.append, max_wait_s=30) == 30
    assert "starting anyway" in lines[-1]
    assert runner.wait_for_gpu(max_wait_s=0, log=lines.append) == 0
