"""Task 7 (C1), stand-alone part: training curve, expected epochs, speed table script."""

import importlib.util
import json
import os

import pytest

from mh3.agent.training_facts import expected_epochs, load_speed_table, training_curve
from mh3.config import FIXED

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE_RUN = os.path.join(REPO, "tests", "fixtures", "train_run_hub_B2")


def load_script():
    spec = importlib.util.spec_from_file_location("speed_table", os.path.join(REPO, "scripts", "speed_table.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ training curve

def test_training_curve_parses_log():
    # first and last 5 epoch lines of hub-B2 B2-20261217-152233-e39c2f, the lines around
    # 25/50/75 % of the 480 s, and the train_meta JSON that train.py prints after them
    curve = training_curve(FIXTURE_RUN)
    assert curve["epochs"] == 148
    assert curve["loss_at"] == {"25%": 0.1744, "50%": 0.1127, "75%": 0.0759, "end": 0.0693}


def test_training_curve_missing_log_is_none(tmp_path):
    assert training_curve(str(tmp_path)) is None
    assert training_curve(str(tmp_path / "no-such-run")) is None
    (tmp_path / "train.log").write_text("")
    assert training_curve(str(tmp_path)) is None
    (tmp_path / "train.log").write_text("Traceback (most recent call last):\nRuntimeError: CUDA out of memory\n")
    assert training_curve(str(tmp_path)) is None


def test_training_curve_skips_malformed_lines_and_reads_crlf(tmp_path):
    (tmp_path / "train.log").write_bytes(
        b"epoch 1 steps 4 loss 0.9000 t 2/60s\r\n"
        b"epoch two steps 8 loss 0.8 t 4/60s\r\n"
        b"epoch 2 steps 8 loss abc t 4/60s\r\n"
        b"UserWarning: something\r\n"
        b"epoch 3 steps 12 loss 0.5000 t 31/60s\r\n"
        b"epoch 4 steps 1\xff\r\n"
        b"epoch 4 steps 16 loss 0.4000 t 60/60s\r\n"
        b'{\r\n  "epochs": 4\r\n}\r\n')
    curve = training_curve(str(tmp_path))
    assert curve == {"epochs": 4, "loss_at": {"25%": 0.9, "50%": 0.5, "75%": 0.5, "end": 0.4}}


# ------------------------------------------------------------------ expected epochs

def test_expected_epochs_lookup():
    table = {"epochs_per_budget": {"unetplusplus|resnet34|512": 148}}
    assert expected_epochs({"arch": "unetplusplus", "encoder": "resnet34", "crop": 512}, table) == 148
    assert expected_epochs({"arch": "unetplusplus", "encoder": "resnet34", "crop": 256}, table) is None
    assert expected_epochs({"arch": "unetplusplus"}, table) == 148  # encoder and crop from B0


def test_expected_epochs_without_table_or_with_failed_combination():
    cfg = {"arch": "fpn", "encoder": "resnet18", "crop": 256}
    assert expected_epochs(cfg, None) is None
    assert expected_epochs(cfg, {}) is None
    assert expected_epochs(cfg, {"device": "x"}) is None
    assert expected_epochs(cfg, {"epochs_per_budget": {"fpn|resnet18|256": None}}) is None
    assert expected_epochs({"arch": "transformer"}, {"epochs_per_budget": {}}) is None


def test_load_speed_table(tmp_path):
    assert load_speed_table(str(tmp_path / "missing.json")) is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert load_speed_table(str(bad)) is None
    good = tmp_path / "speed_table.json"
    good.write_text(json.dumps({"device": "Tesla V100-SXM2-32GB", "epochs_per_budget": {"unet|resnet34|512": 263}}))
    table = load_speed_table(str(good))
    assert expected_epochs({}, table) == 263


# ------------------------------------------------------------------ speed table script, pure parts

def test_speed_table_keys_cover_arch_encoder_crop():
    st = load_script()
    keys = st.combos()
    assert len(keys) == 18 == len(set(keys))
    assert keys[0] == "unet|resnet18|256"
    assert "unetplusplus|resnet34|512" in keys and "fpn|efficientnet-b0|512" in keys
    cfg = st.config_for("fpn|efficientnet-b0|256")
    assert (cfg["arch"], cfg["encoder"], cfg["crop"]) == ("fpn", "efficientnet-b0", 256)
    assert cfg["loss"] == "ce+dice" and cfg["lr"] == 3e-4  # everything else from B0


def test_speed_table_only_selects_and_rejects_unknown_keys():
    st = load_script()
    assert st.select_keys("fpn|resnet18|256, unet|resnet34|512") == ["unet|resnet34|512", "fpn|resnet18|256"]
    assert st.select_keys(None) == st.combos()
    with pytest.raises(ValueError, match="unet\\|resnet50\\|512"):
        st.select_keys("unet|resnet50|512")


def test_speed_table_scaling_removes_warm_up():
    st = load_script()
    meta = {"steps": 340, "train_seconds": 60.0, "n_train": 143, "batch_size": 8}  # 17 steps per epoch
    # first epoch 5 s with warm-up, then 323 steps in 55 s
    rows = [{"epoch": 1, "steps": 17, "t": 5.0}, {"epoch": 20, "steps": 340, "t": 60.0}]
    rate = 323 / 55
    want = -(-(17 + rate * (FIXED["budget_s"] - 5)) // 17)  # ceil: the last, cut epoch counts
    assert st.scale_epochs(meta, rows, FIXED["budget_s"]) == want == 166
    # a plain epochs/seconds scale would give 160 (20 / 60 * 480): the warm-up counted eight times.
    # Without a second epoch line: plain scale of steps.
    assert st.scale_epochs(meta, rows[:1], 480) == 160
    assert st.scale_epochs({"steps": 0, "train_seconds": 0.0, "n_train": 3, "batch_size": 3}, [], 480) is None
    assert st.scale_epochs({}, [], 480) is None


def test_speed_table_scaling_matches_the_real_8_minute_run():
    # The first 60 s of the real hub-B2 log (unetplusplus|resnet34|512, 148 epochs in 480 s)
    st = load_script()
    from mh3.agent.training_facts import parse_train_log
    log = os.path.join(REPO, "harness", "registry", "runs", "hub-B2", "train_runs",
                       "B2-20261217-152233-e39c2f", "train.log")
    if not os.path.exists(log):
        pytest.skip("registry log not present")
    rows = [r for r in parse_train_log(log) if r["t"] <= 60]
    meta = {"steps": rows[-1]["steps"], "train_seconds": rows[-1]["t"], "n_train": 143, "batch_size": 8}
    assert abs(st.scale_epochs(meta, rows, 480) - 148) <= 3


def test_speed_table_writes_after_every_combination_and_nulls_failures(tmp_path, monkeypatch):
    st = load_script()
    out = tmp_path / "speed_table.json"
    seen = []

    def fake_measure(key, seconds, runs_dir, run_kwargs=None):
        seen.append(json.loads(out.read_text())["epochs_per_budget"] if out.exists() else None)
        if key.startswith("fpn"):
            return None, None, "training exited with code 1"
        return 100, "Tesla V100-SXM2-32GB", None

    monkeypatch.setattr(st, "measure", fake_measure)
    assert st.main(["--platform", "x", "--out", str(out), "--only", "unet|resnet18|256,fpn|resnet18|256"]) == 0
    table = json.loads(out.read_text())
    assert table == {"device": "Tesla V100-SXM2-32GB", "seconds": 60, "budget_s": FIXED["budget_s"], "seed": 0,
                     "epochs_per_budget": {"unet|resnet18|256": 100, "fpn|resnet18|256": None}}
    assert seen == [None, {"unet|resnet18|256": 100}]  # written after the first combination already
    # --only redoes one key and keeps the others
    monkeypatch.setattr(st, "measure", lambda key, seconds, runs_dir, run_kwargs=None: (120, "Tesla V100-SXM2-32GB", None))
    assert st.main(["--platform", "x", "--out", str(out), "--only", "fpn|resnet18|256"]) == 0
    assert json.loads(out.read_text())["epochs_per_budget"] == {"unet|resnet18|256": 100, "fpn|resnet18|256": 120}


def test_speed_table_refuses_to_mix_devices(tmp_path, monkeypatch):
    st = load_script()
    out = tmp_path / "speed_table.json"
    out.write_text(json.dumps({"device": "Tesla V100-SXM2-32GB", "epochs_per_budget": {"unet|resnet18|256": 100}}))
    monkeypatch.setattr(st, "measure", lambda key, seconds, runs_dir, run_kwargs=None: (300, "NVIDIA A100-SXM4-40GB", None))
    assert st.main(["--platform", "x", "--out", str(out), "--only", "fpn|resnet18|256"]) == 1
    assert json.loads(out.read_text())["epochs_per_budget"] == {"unet|resnet18|256": 100}


def test_speed_table_dry_run_trains_nothing(tmp_path, monkeypatch, capsys):
    st = load_script()
    monkeypatch.setattr(st, "measure", lambda *a, **k: pytest.fail("dry run must not train"))
    out = tmp_path / "speed_table.json"
    assert st.main(["--platform", "x", "--out", str(out), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "unetplusplus|resnet34|512" in text and str(out) in text and "18" in text
    assert not out.exists()


def test_speed_table_default_out_is_per_platform():
    st = load_script()
    assert st.default_out("split_v2") == os.path.join(st.REPO, "results", "split_v2", "speed_table.json")
    with pytest.raises(ValueError):
        st.default_out("../x")
