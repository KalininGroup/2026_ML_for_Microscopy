"""B0 reference and noise band from the run's own platform (harness v3, Task 2)."""

import importlib.util
import json
import os
import sys

import pytest

from mh3.agent.loop import check_platform

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V100, A100 = "Tesla V100-SXM2-32GB", "NVIDIA A100-SXM4-40GB"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summary(tmp_path, device):
    p = tmp_path / "b0_summary.json"
    p.write_text(json.dumps({"track": "B0", "device": device, "iou_martensite": {"mean": 0.80, "std": 0.002}}))
    return str(p)


def _b0_results(tmp_path, metas):
    """A results root with one B0 logbook row per (layout folder, device) in metas."""
    root = tmp_path / "results"
    (root / "logbook").mkdir(parents=True)
    val = {"iou_martensite": 0.80, "iou_ferrite": 0.91, "miou": 0.85, "precision_martensite": 0.8,
           "recall_martensite": 0.8, "frac_err_pp": 1.0, "frac_mae_pp": 3.0}
    rows = []
    for seed, (sub, device) in enumerate(metas):
        run_id = f"B0-{seed}"
        rows.append({"run_id": run_id, "status": "ok", "seed": seed, "gpu_seconds": 480.0,
                     "val": {k: v + 0.001 * seed for k, v in val.items()}})
        (root / sub / run_id).mkdir(parents=True)
        (root / sub / run_id / "train_meta.json").write_text(json.dumps({"device": device}))
    (root / "logbook" / "B0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(root)


def test_summary_records_device(tmp_path):
    root = _b0_results(tmp_path, [("runs", V100), ("runs", V100)])
    summary = _script("summarize_track").build_summary("B0", root)
    assert summary["device"] == V100
    assert summary["n_runs"] == 2


def test_summary_finds_the_registry_layout(tmp_path):
    root = _b0_results(tmp_path, [("train_runs", V100), ("train_runs", V100)])
    assert _script("summarize_track").build_summary("B0", root)["device"] == V100


def test_summary_rejects_runs_from_two_gpus(tmp_path):
    root = _b0_results(tmp_path, [("runs", V100), ("runs", A100)])
    with pytest.raises(ValueError, match="different GPUs"):
        _script("summarize_track").build_summary("B0", root)


def test_check_platform_rejects_other_gpu(tmp_path):
    with pytest.raises(RuntimeError, match="make a B0 on this platform first"):
        check_platform(_summary(tmp_path, V100), A100)


def test_check_platform_passes_same_gpu(tmp_path):
    check_platform(_summary(tmp_path, V100), V100)
    check_platform(_summary(tmp_path, V100), None)    # no GPU known here (fake run, CPU): nothing to compare
    check_platform(_summary(tmp_path, None), A100)    # an old summary without a device


def test_run_agent_requires_b0_summary(monkeypatch):
    run_agent = _script("run_agent")
    monkeypatch.setattr(sys, "argv", ["run_agent.py", "--track", "B2"])
    with pytest.raises(SystemExit) as e:
        run_agent.main()
    assert e.value.code == 2


def test_train_device_is_local_and_cpu_is_a_platform(tmp_path):
    run_agent = _script("run_agent")

    def probe():
        raise AssertionError("a fake run must not read any device")
    assert run_agent.train_device(True, probe=probe) is None
    device = run_agent.train_device(False, probe=lambda: "cpu")
    assert device == "cpu"
    with pytest.raises(RuntimeError, match="make a B0 on this platform first"):
        check_platform(_summary(tmp_path, V100), device)
