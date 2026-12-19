"""scripts/replay_live.py on a tiny synthetic root (no recorded data needed)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "replay_live.py"
_spec = importlib.util.spec_from_file_location("replay_live", SCRIPT)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

SCORED = "20261217-145051-um-mems-gap-LIVE"
SANDBOX = "20261217-141945-um-tilt-height"


def _ev(seq, module, action, params=None, image=None, why="", confidence=None):
    return {"v": 1, "run_id": "x", "seq": seq, "ts": 0.0, "t": float(seq), "module": module, "action": action,
            "params": params or {}, "image": image, "why": why, "confidence": confidence, "ledger": {}}


def _mf(value, good, method="um-mems-gap", px=10.0):
    return json.dumps({"value": value, "value_px": px, "n_samples": 4, "spread": 0.0, "method": method,
                       "details": {"good": good, "ok": True}})


def _frames(run_dir: Path, n: int, raw: bool) -> None:
    (run_dir / "frames").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        a = rng.integers(0, 65535, (768, 1024), dtype=np.uint16)
        Image.fromarray((a // 257).astype(np.uint8)[::2, ::2]).save(run_dir / "frames" / f"{i:05d}.png")
        if raw:
            (run_dir / "frames_raw").mkdir(exist_ok=True)
            Image.fromarray(a).save(run_dir / "frames_raw" / f"{i:05d}.png")


def _write_trace(run_dir: Path, events: list[dict]) -> None:
    (run_dir / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


@pytest.fixture
def root(tmp_path):
    """One scored agent run (raw frames) and one sandbox scripted run (8-bit only), plus a manifest."""
    sc = tmp_path / "runs" / SCORED
    _frames(sc, 3, raw=True)
    acq = {"mag": 2500.0, "focus": 0.0094, "stage_x": 1e-5, "stage_y": 2e-5}
    _write_trace(sc, [
        _ev(0, "instrument", "set", {"srot": 0.0, "tilt": 0.0, "mag": 2500.0}),
        _ev(1, "instrument", "acquire", acq, image="frames/00000.png"),
        _ev(2, "measure", "result", {"answer": {"value": 1.6e-6}}, confidence=0.5),
        _ev(3, "agent", "tool_call", {"tool": "run_stage", "input": {"name": "measure"}}),
        _ev(4, "instrument", "acquire", acq, image="frames/00001.png"),
        _ev(5, "agent", "tool_call", {"tool": "measure_feature"}, why=_mf(1.54e-6, True)),
        _ev(6, "instrument", "set", {"tilt": 0.9}),  # server clamps to 0.785
        _ev(7, "instrument", "acquire", acq, image="frames/00002.png"),
        _ev(8, "agent", "tool_call", {"tool": "measure_feature"}, why=_mf(4e-7, False, "otsu-runs")[:100]),
        _ev(9, "agent", "tool_call", {"tool": "measure_feature", "error": True}, why="Error: TwinError: 502"),
    ])
    sb = tmp_path / "sandbox_runs" / SANDBOX
    _frames(sb, 1, raw=False)
    _write_trace(sb, [
        _ev(0, "instrument", "set", {"tilt": 0.4, "srot": 0.3, "mag": 880}),
        _ev(1, "instrument", "acquire", {"mag": 880.0}, image="frames/00000.png"),
        _ev(2, "measure", "result", {"answer": {}}, confidence=0.0),
    ])
    (tmp_path / "dataset").mkdir()
    lines = ["run,challenge,source,frame_8bit,frame_raw16"]
    for i in range(3):
        lines.append(f"{SCORED},um-mems-gap,scored,runs/{SCORED}/frames/{i:05d}.png,runs/{SCORED}/frames_raw/{i:05d}.png")
    lines.append(f"{SANDBOX},um-tilt-height,sandbox,sandbox_runs/{SANDBOX}/frames/00000.png,")
    lines.append("gone,um-tilt-height,sandbox,sandbox_runs/gone/frames/00000.png,")
    (tmp_path / "dataset" / "manifest.csv").write_text("\n".join(lines) + "\n")
    return tmp_path


def test_challenge_and_path_mapping(root):
    assert R.challenge_of(SCORED) == "um-mems-gap" and R.challenge_of(SANDBOX) == "um-tilt-height"
    runs = R.discover_runs(root)
    assert [(r["run"], r["source"]) for r in runs] == [(SCORED, "scored"), (SANDBOX, "sandbox")]
    # a teammate's prefix is dropped; an oldmain run listed under sandbox_runs/ is found in its own group
    assert R.resolve(root, f"/elsewhere/runs/{SCORED}/frames/00001.png") == root / "runs" / SCORED / "frames/00001.png"
    assert R.resolve(root, "runs/nope/frames/00000.png") is None
    old = root / "sandbox_runs_oldmain" / "r1" / "frames"
    old.mkdir(parents=True)
    (old / "00000.png").write_bytes(b"x")
    assert R.resolve(root, "sandbox_runs/r1/frames/00000.png") == old / "00000.png"
    assert R.resolve(root, f"other/root/runs/{SCORED}/frames/00002.png") == root / "runs" / SCORED / "frames/00002.png"
    cov = R.manifest_coverage(root, runs)
    assert cov["rows"] == 5 and cov["frame_8bit_resolved"] == 4 and cov["raw16_listed"] == 3
    assert cov["raw16_resolved"] == 3 and cov["runs_not_in_manifest"] == []


def test_frames_selected_and_readout_rebuilt(root):
    limits = R._schema_limits()
    run = R.discover_runs(root)[0]
    items = R.select_frames(run, R.load_trace(run["dir"] / "trace.jsonl"), False, False, limits)
    assert [it["selection"] for it in items] == ["tool", "tool", "tool"]
    a, b, c = items
    assert a["image"] == "frames/00001.png" and a["recorded"]["value"] == pytest.approx(1.54e-6)
    assert a["recorded"]["good"] is True
    assert a["context"] == {"value": 1.6e-6, "confidence": 0.5, "debug": {}}  # last measure.result before the frame
    assert b["recorded"]["truncated"] and b["recorded"]["good"] is False  # otsu-runs is always good=false
    assert c["skip"] == "tool call failed: no frame"
    ro = R.build_ro(a["acq"], a["controls"])
    assert ro["pixel"] == pytest.approx(0.127 / 2500 / 1024) and ro["stage"]["tilt"] == 0.0
    assert ro["stage"]["x"] == 1e-5 and "tilt" not in ro  # real readouts carry tilt under stage
    assert b["controls"]["tilt"] == pytest.approx(math.pi / 4)  # 0.9 clamped like the server does
    # --stage-frames adds the measure stage's frame; --all-frames every frame
    items = R.select_frames(run, R.load_trace(run["dir"] / "trace.jsonl"), True, False, limits)
    assert next((it["image"], it["selection"]) for it in items) == ("frames/00000.png", "stage")
    items = R.select_frames(run, R.load_trace(run["dir"] / "trace.jsonl"), False, True, limits)
    assert sum(it["selection"] == "frame" for it in items) == 1 and len(items) == 4


def test_load_frame_raw_and_8bit(root):
    img, kind = R.load_frame(root / "runs" / SCORED, "frames/00000.png")
    assert kind == "raw16" and img.shape == (768, 1024) and img.dtype == np.uint16
    img, kind = R.load_frame(root / "sandbox_runs" / SANDBOX, "frames/00000.png")
    assert kind == "8bit-upsampled" and img.shape == (768, 1024) and img.dtype == np.uint16
    assert R.load_frame(root / "sandbox_runs" / SANDBOX, "frames/00009.png")[1] == "missing frame file"


def test_label_verdicts():
    tol = 0.03
    pos = R.labels_for("scored", "um-mems-gap")
    assert pos["truth"] == 1.5416e-6
    assert R.verdict(1.55e-6, True, pos, tol) == "correct"
    assert R.verdict(1.70e-6, True, pos, tol) == "false_accept"
    assert R.verdict(1.55e-6, False, pos, tol) == "missed"
    assert R.verdict(4e-7, False, pos, tol) == "rejected"
    neg = R.labels_for("scored", "um-mems-width")
    assert neg["truth"] is None and neg["wrong"] == [4.822e-6]
    assert R.verdict(4.83e-6, True, neg, 0.02) == "false_accept"  # within tolerance of a known-wrong value
    assert R.verdict(3.3e-6, True, neg, 0.02) == "accepted"  # not provably wrong
    assert R.verdict(None, False, neg, 0.02) == "rejected"
    sb = R.labels_for("sandbox", "um-mems-width")
    assert sb["truth"] == 3.319e-6 and R.verdict(3.3e-6, True, sb, 0.02) == "correct"
    assert R.labels_for("sandbox", "um-asic-pad")["label"] == "none"


def test_replay_end_to_end_and_compare(root, tmp_path, monkeypatch):
    from microscopy import measure
    from microscopy.measure.generic import Measurement

    calls = []

    def fake_measure(img, ro, spec, context=None):
        calls.append((img.shape, ro["pixel"], context))
        return Measurement(1.55e-6, 10.0, 4, 0.0, spec.challenge_id, {"good": True})

    monkeypatch.setattr(measure, "measure_feature", fake_measure)
    out = tmp_path / "out_before"
    assert R.main(["--root", str(root), "--out", str(out), "--workers", "1", "--challenges", "um-mems-gap"]) == 0
    s = json.loads((out / "summary.json").read_text())
    r = s["runs"][SCORED]
    assert (r["n"], r["n_tool"], r["n_skipped"]) == (3, 3, 1)
    assert r["good_before"] == 1 and r["good_now"] == 2
    assert r["correct_before"] == 1 and r["correct_now"] == 2 and r["false_accept_now"] == 0
    assert s["reproduction"]["n"] == 2 and s["reproduction"]["within_1pct"] == 1  # 1.54 -> 1.55 is 0.65 %
    assert calls[0][0] == (768, 1024) and calls[0][2]["value"] == 1.6e-6
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and rows[0]["verdict_now"] == "correct"

    def wrong_measure(img, ro, spec, context=None):
        return Measurement(2.0e-6, 10.0, 4, 0.0, spec.challenge_id, {"good": True})

    monkeypatch.setattr(measure, "measure_feature", wrong_measure)
    after = tmp_path / "out_after"
    assert R.main(["--root", str(root), "--out", str(after), "--workers", "1", "--challenges", "um-mems-gap"]) == 0
    assert R.main(["--compare", str(out), str(after)]) == 0
    md = (after / "compare.md").read_text()
    assert "2 -> **0**" in md  # correct_now dropped
    assert "0 -> **2**" in md  # false accepts rose


def test_missing_root_exits_2(tmp_path, capsys):
    assert R.main(["--root", str(tmp_path / "nope")]) == 2
    assert "does not exist" in capsys.readouterr().err
    assert R.main(["--compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 2
