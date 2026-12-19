"""Tests for scripts/e19_labels.py (E19 label reader) and the page codec it shares."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e19_labels as L  # noqa: E402

H, W = 48, 64
IMAGES = {f"img{k}": {"name": f"Image {k}", "sha256": f"{k:064x}", "row": k, "prepared_file": f"data/e19/prepared/e19_r{k}_x.png"}
          for k in (1, 2, 3)}


def blocky_mask(seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((H, W), np.uint8)
    for _ in range(12):
        y, x = rng.integers(0, H), rng.integers(0, W)
        m[y:y + rng.integers(1, 15), x:x + rng.integers(1, 20)] = rng.integers(0, 4)
    m[0, 0] = 3
    m[-1, -1] = 1
    return m


def make(masks=None, done=None):
    masks = masks or {iid: blocky_mask(i) for i, iid in enumerate(IMAGES)}
    return L.build_export_obj("Test Person", masks, IMAGES, done=done), masks


def read(obj, **kw):
    return L.read_export(json.dumps(obj).encode(), expected=IMAGES, check_files=False, size=(H, W), **kw)


@pytest.mark.parametrize("m", [np.zeros((H, W), np.uint8), np.full((H, W), 2, np.uint8),
                               np.arange(H * W, dtype=np.int64).reshape(H, W).astype(np.uint8) % 4])
def test_codec_round_trip_edge_cases(m):
    rle = L.encode_rle(m)
    assert sum(rle[1::2]) == m.size
    assert np.array_equal(L.decode_rle(rle, m.size).reshape(m.shape), m)


def test_round_trip_exact():
    obj, masks = make()
    ex = read(obj)
    assert ex["annotator"] == "Test Person" and set(ex["images"]) == set(IMAGES)
    for iid, m in masks.items():
        got = ex["images"][iid]["mask"]
        assert got.dtype == np.uint8 and got.shape == (H, W)
        assert np.array_equal(got, m)
        assert ex["images"][iid]["counts"]["unsure"] == int((m == 3).sum())


def test_only_done_images_count():
    obj, _ = make(done={"img1": True, "img2": False, "img3": True})
    assert set(read(obj)["images"]) == {"img1", "img3"}
    assert set(read(obj, include_undone=True)["images"]) == set(IMAGES)


def test_image_hash_mismatch_refused():
    obj, _ = make()
    bad = copy.deepcopy(obj)
    bad["images"][1]["image_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="image hash mismatch"):
        read(bad)


def test_mask_checksum_mismatch_refused():
    obj, _ = make()
    bad = copy.deepcopy(obj)
    rle = bad["images"][0]["rle"]
    j = next(i for i in range(0, len(rle) - 2, 2) if rle[i] != rle[i + 2])
    rle[j], rle[j + 2] = rle[j + 2], rle[j]          # same pixel total, different mask
    bad["images"][0]["counts"] = None
    with pytest.raises(ValueError, match="CRC-32"):
        read(bad)


@pytest.mark.parametrize("rle", [[1, 5], [1, -1, 0, H * W + 1], [4, H * W], [1, H * W, 0], [True, H * W]])
def test_bad_run_lists_refused(rle):
    obj, _ = make()
    bad = copy.deepcopy(obj)
    bad["images"][0]["rle"] = rle
    with pytest.raises(ValueError):
        read(bad)


def test_unknown_image_and_wrong_size_refused():
    obj, _ = make()
    bad = copy.deepcopy(obj)
    bad["images"][0]["id"] = "img9"
    with pytest.raises(ValueError, match="unknown image"):
        read(bad)
    with pytest.raises(ValueError, match="mask size"):
        L.read_export(obj, expected=IMAGES, check_files=False, size=(2048, 2048))


def test_write_labels_exact_and_no_overwrite(tmp_path):
    obj, masks = make()
    raw = json.dumps(obj).encode()
    ex = L.read_export(raw, expected=IMAGES, check_files=False, size=(H, W))
    log = tmp_path / "sha.txt"
    d, written = L.write_labels(ex, tmp_path / "labels", log, root=tmp_path)
    for iid, m in masks.items():
        png = d / f"e19_r{IMAGES[iid]['row']}_x__labels.png"
        assert np.array_equal(np.asarray(Image.open(png)), m)
    assert (d / "export.json").read_bytes() == raw
    lines = [ln for ln in log.read_text().splitlines() if not ln.startswith("#")]
    assert len(lines) == len(written)
    for ln in lines:
        sha, rel = ln.split("  ", 1)
        assert L.sha256_hex((tmp_path / rel).read_bytes()) == sha
    with pytest.raises(FileExistsError):
        L.write_labels(ex, tmp_path / "labels", log, root=tmp_path)


def test_compare_identical_and_unsure_left_out():
    obj, masks = make()
    ea = read(obj)
    rows = L.compare(ea, read(obj))
    assert all(r["iou"] == 1.0 and r["diff_pp"] == 0 for r in rows)
    m2 = {iid: m.copy() for iid, m in masks.items()}
    m2["img1"][masks["img1"] == 1] = 3                # b marks a's carbide unsure: left out, no penalty on carbide+shell IoU
    eb = read(L.build_export_obj("Other", m2, IMAGES))
    r = [x for x in L.compare(ea, eb) if x["image"] == "Image 1"][0]
    assert r["iou"] == 1.0
    a = masks["img1"]
    valid = (a != 3) & (m2["img1"] != 3)
    assert r["frac_a_pct"] == pytest.approx(round(100 * (np.isin(a, [1, 2]) & valid).sum() / valid.sum(), 3))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_codec_matches_python():
    """The CODEC block of the page encodes and checksums exactly like this module."""
    html = (ROOT / "tools" / "label_new_metal" / "template.html").read_text(encoding="utf-8")
    codec = html.split("// BEGIN CODEC", 1)[1].split("// END CODEC", 1)[0]
    m = blocky_mask(7)
    js = codec + (
        "\nvar m = Uint8Array.from(" + json.dumps(m.ravel().tolist()) + ");"
        "\nvar r = CODEC.rleEncode(m), back = CODEC.rleDecode(r, m.length);"
        "\nconsole.log(JSON.stringify({rle: r, crc: CODEC.crc32(m), counts: CODEC.counts(m),"
        " same: back.every(function (v, i) { return v === m[i]; })}));"
    )
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["rle"] == L.encode_rle(m)
    assert out["crc"] == L.crc32_hex(m.ravel())
    assert out["counts"] == [int((m == v).sum()) for v in range(4)]
    assert out["same"]
