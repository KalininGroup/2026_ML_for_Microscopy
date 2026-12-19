"""Per-field image facts and the analyst's error-map content (harness v3 Task 8, C2)."""

import ast
import base64
import importlib.util
import io
import json
import math
import os

import numpy as np
import pytest
from PIL import Image

from mh3.agent.field_facts import (MAX_SIDE_PX, analyst_content, b0_run_dir, field_facts,
                                   load_val_images)

PER = [{"id": "a", "iou_martensite": 0.9, "frac_pred": 0.30, "frac_gt": 0.31},
       {"id": "b", "iou_martensite": 0.4, "frac_pred": 0.20, "frac_gt": 0.35},
       {"id": "c", "iou_martensite": 0.7, "frac_pred": 0.25, "frac_gt": 0.28}]


def _images():
    return {"a": np.full((4, 4), 50, np.uint8), "b": np.full((4, 4), 200, np.uint8),
            "c": np.arange(16, dtype=np.uint8).reshape(4, 4)}


def _facts():
    return field_facts(_images(), PER)


def _run_dir(root, name, ids, size=(8, 6)):
    d = root / name
    (d / "error_maps_val").mkdir(parents=True)
    for sid in ids:
        Image.new("RGB", size, (120, 120, 120)).save(d / "error_maps_val" / f"{sid}.png")
    return str(d)


def _split(blocks):
    texts = [b for b in blocks if b["type"] == "text"]
    imgs = [b for b in blocks if b["type"] == "image"]
    return texts, imgs


def test_field_facts_values():
    images = {"a": np.full((4, 4), 50, np.uint8), "b": np.full((4, 4), 200, np.uint8)}
    facts = field_facts(images, PER[:2])
    assert [f["id"] for f in facts] == ["b", "a"]                     # worst IoU first
    by_id = {f["id"]: f for f in facts}
    assert by_id["a"]["gray_mean"] == 50.0 and by_id["b"]["gray_mean"] == 200.0
    assert by_id["a"]["gray_std"] == 0.0
    assert by_id["b"] == {"id": "b", "iou_martensite": 0.4, "true_frac": 0.35, "pred_frac": 0.2,
                          "gray_mean": 200.0, "gray_std": 0.0}


def test_field_facts_missing_image_and_nan():
    per = PER + [{"id": "d", "iou_martensite": float("nan"), "frac_pred": 0.01, "frac_gt": 0.0},
                 {"id": "e", "iou_martensite": 0.123456, "frac_pred": float("nan"), "frac_gt": float("nan")}]
    facts = field_facts({"a": np.full((4, 4), 50, np.uint8)}, per)
    assert [f["id"] for f in facts] == ["e", "b", "c", "a", "d"]      # NaN IoU sorts last
    by_id = {f["id"]: f for f in facts}
    assert by_id["b"]["gray_mean"] is None and by_id["b"]["gray_std"] is None
    assert by_id["d"]["iou_martensite"] is None
    assert by_id["e"]["iou_martensite"] == 0.1235
    assert by_id["e"]["true_frac"] is None and by_id["e"]["pred_frac"] is None
    json.loads(json.dumps(facts, allow_nan=False))                    # no NaN reaches the JSON


def test_load_val_images_reads_given_ids_and_skips_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("MH3_DATA", raising=False)
    for sub in ("images", "masks"):
        (tmp_path / "processed" / sub).mkdir(parents=True)
    Image.fromarray(np.full((4, 5), 77, np.uint8)).save(tmp_path / "processed" / "images" / "v1.png")
    Image.fromarray(np.zeros((4, 5), np.uint8)).save(tmp_path / "processed" / "masks" / "v1.png")
    Image.fromarray(np.full((4, 5), 9, np.uint8)).save(tmp_path / "processed" / "images" / "t9.png")
    Image.fromarray(np.zeros((4, 5), np.uint8)).save(tmp_path / "processed" / "masks" / "t9.png")
    out = load_val_images(["v1", "gone"], data_root=str(tmp_path))
    assert list(out) == ["v1"] and out["v1"].shape == (4, 5) and int(out["v1"][0, 0]) == 77
    assert "MH3_DATA" not in os.environ                               # env restored


def test_analyst_content_has_maps(tmp_path):
    facts = _facts()
    run = _run_dir(tmp_path, "run", ["a", "b", "c"])
    b0 = _run_dir(tmp_path, "b0", ["a", "b", "c"])
    blocks = analyst_content(run, b0, facts)
    texts, imgs = _split(blocks)
    assert len(texts) == 1 and len(imgs) == 6 and blocks[0]["type"] == "text"
    for b in imgs:
        assert b["source_type"] == "base64" and b["mime_type"] == "image/png"
        assert Image.open(io.BytesIO(base64.b64decode(b["data"]))).format == "PNG"
    text = texts[0]["text"]
    assert "Images in order: 1 = field b, this run; 2 = field b, B0; 3 = field c, this run" in text
    assert "6 = field a, B0." in text
    assert "missing" not in text
    assert text.index("b  0.4") < text.index("c  0.7") < text.index("a  0.9")   # table worst first
    assert "Red pixels" in text and "Blue pixels" in text and "Yellow pixels" in text


def test_analyst_content_without_maps(tmp_path):
    run = tmp_path / "run"
    run.mkdir()                                                       # a failed run: no error_maps_val
    blocks = analyst_content(str(run), None, _facts())
    texts, imgs = _split(blocks)
    assert imgs == [] and len(texts) == 1
    text = texts[0]["text"]
    assert "error maps missing" in text
    assert "field b (this run); field c (this run); field a (this run)" in text
    assert "No images follow" in text
    assert "B0 error maps are not available on this platform." in text


def test_analyst_content_names_each_missing_map(tmp_path):
    run = _run_dir(tmp_path, "run", ["b", "a"])                        # c missing in this run
    b0 = _run_dir(tmp_path, "b0", ["b"])                                # c and a missing in B0
    texts, imgs = _split(analyst_content(run, b0, _facts()))
    assert len(imgs) == 3
    text = texts[0]["text"]
    assert "Images in order: 1 = field b, this run; 2 = field b, B0; 3 = field a, this run." in text
    assert "error maps missing for: field c (this run); field c (B0); field a (B0)." in text
    assert "not available on this platform" not in text


def test_analyst_content_without_b0(tmp_path):
    run = _run_dir(tmp_path, "run", ["a", "b", "c"])
    texts, imgs = _split(analyst_content(run, None, _facts(), k=2))
    assert len(imgs) == 2
    text = texts[0]["text"]
    assert "B0 error maps are not available on this platform." in text
    assert "Images in order: 1 = field b, this run; 2 = field c, this run." in text
    assert "missing" not in text


def test_large_map_is_shrunk(tmp_path):
    run = _run_dir(tmp_path, "run", ["b"], size=(2000, 300))
    texts, imgs = _split(analyst_content(run, None, _facts(), k=1))
    im = Image.open(io.BytesIO(base64.b64decode(imgs[0]["data"])))
    assert im.size == (MAX_SIDE_PX, 235) and im.format == "PNG"
    assert "The map of field b (this run) was shrunk from 2000x300 to 1568x235 pixels" in texts[0]["text"]


def test_no_facts(tmp_path):
    texts, imgs = _split(analyst_content(str(tmp_path), None, []))
    assert imgs == [] and "This run has no per-field scores." in texts[0]["text"]


def test_b0_run_dir(tmp_path):
    results = tmp_path / "results"
    (results / "runs" / "B0-x").mkdir(parents=True)
    summary = tmp_path / "b0_summary.json"
    assert b0_run_dir(str(summary), str(results)) is None              # no summary
    summary.write_text(json.dumps({"track": "B0"}))
    assert b0_run_dir(str(summary), str(results)) is None              # no run_ids
    summary.write_text(json.dumps({"run_ids": ["B0-gone", "B0-x"]}))
    assert b0_run_dir(str(summary), str(results)) is None              # first run dir absent
    summary.write_text(json.dumps({"run_ids": ["B0-x", "B0-y"]}))
    assert b0_run_dir(str(summary), str(results)) == os.path.join(str(results), "runs", "B0-x")


def _content_for_message(tmp_path):
    run = _run_dir(tmp_path, "run", ["a", "b", "c"])
    return analyst_content(run, None, _facts(), k=1)


def test_content_is_a_langchain_image_block(tmp_path):
    pytest.importorskip("langchain_core")
    from langchain_core.messages import HumanMessage
    from langchain_core.messages.content import is_data_content_block
    msg = HumanMessage(content=_content_for_message(tmp_path))
    assert msg.content[1]["mime_type"] == "image/png"
    assert is_data_content_block(msg.content[1]) and not is_data_content_block(msg.content[0])
    # Run the installed langchain-anthropic converter offline. Its module cannot be imported on
    # machines that block anthropic's jiter DLL, so take the function from the installed source.
    spec = importlib.util.find_spec("langchain_anthropic")
    if spec is None:
        pytest.skip("langchain_anthropic is not installed")
    src_path = os.path.join(os.path.dirname(spec.origin), "chat_models.py")
    with open(src_path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_format_data_content_block")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), src_path, "exec"), ns)
    out = ns["_format_data_content_block"](msg.content[1])
    assert out["type"] == "image" and out["source"]["type"] == "base64"
    assert out["source"]["media_type"] == "image/png" and out["source"]["data"] == msg.content[1]["data"]


def test_content_formats_for_anthropic(tmp_path):
    try:
        from langchain_anthropic.chat_models import _format_messages
    except ImportError as e:  # e.g. Windows Application Control blocks anthropic's jiter DLL
        pytest.skip(f"langchain_anthropic cannot be imported here: {e}")
    from langchain_core.messages import HumanMessage
    msg = HumanMessage(content=_content_for_message(tmp_path))
    _, formatted = _format_messages([msg], model="claude-opus-5-5")
    blocks = formatted[0]["content"]
    assert blocks[0]["type"] == "text"
    img = blocks[1]
    assert img["type"] == "image" and img["source"]["type"] == "base64"
    assert img["source"]["media_type"] == "image/png"
