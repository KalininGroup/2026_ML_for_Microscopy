"""End-to-end self-test of the P3 labelling tool, no human needed.

    .venv/Scripts/python.exe tools/label_tiles/test_label_tiles.py      (prints the fake summary)
    .venv/Scripts/python.exe -m pytest tools/label_tiles/test_label_tiles.py

1. Rebuilds tools/label_tiles/index.html and checks it: 12 tiles x 4 grey-level images
   embedded, no network URLs, the page script passes `node --check`.
2. Runs the page's own CODEC block (rleEncode / buildExport, extracted from index.html)
   in node to make two fake exports, exactly as the Export button would:
     FAKE_eroded1px : official mask eroded by 1 px (3x3), all 12 tiles marked done
     FAKE_dilated1px: official mask dilated by 1 px (3x3), T01..T08 done, T09 painted
                      but not done (must be ignored)
   and checks the JS run lengths equal the Python mirror (compare_labels.encode_rle) on
   these masks and on edge cases (empty, full, first pixel set, checkerboard).
3. Runs scripts/compare_labels.py on the two files (output to a temp folder, never to
   results/) and checks the numbers against values computed directly.
Without node, step 1's syntax check and the JS side of step 2 are skipped and the
exports are built with the Python mirror instead.
"""
import base64
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_labels as cl  # noqa: E402
import make_label_tiles as mlt  # noqa: E402

PY = sys.executable
NODE = shutil.which("node")
N = mlt.TILE * mlt.TILE


def build_page():
    subprocess.run([PY, str(ROOT / "scripts" / "make_label_tiles.py")], check=True, capture_output=True)
    return (HERE / "index.html").read_text(encoding="utf-8")


def page_parts(html):
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    codec = re.search(r"// BEGIN CODEC\n(.*?)// END CODEC", script, re.S).group(1)
    tileset = json.loads(re.search(r"var TILESET = (\{.*?\});\n", script).group(1))
    return script, codec, tileset


def fake_masks():
    """{tile id: (eroded, dilated, official)} cropped to the tile window."""
    out = {}
    s = np.ones((3, 3), bool)
    for t in mlt.TILES:
        full = np.load(ROOT / "data" / "processed" / "labels" / f"{t['roi']}.npy").astype(bool)
        out[t["id"]] = (cl.crop(ndi.binary_erosion(full, s)), cl.crop(ndi.binary_dilation(full, s)), cl.crop(full))
    return out


def edge_cases():
    first = np.zeros(N, np.uint8)
    first[0] = 1
    checker = (np.indices((mlt.TILE, mlt.TILE)).sum(0) % 2).astype(np.uint8).ravel()
    return [np.zeros(N, np.uint8), np.ones(N, np.uint8), first, checker]


def b64(m):
    return base64.b64encode(np.asarray(m, np.uint8).ravel().tobytes()).decode()


NODE_RUNNER = r"""
const fs = require('fs'), vm = require('vm');
const [codecPath, inPath, outPath] = process.argv.slice(2);
const ctx = {}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(codecPath, 'utf8'), ctx);
const CODEC = ctx.CODEC;
const inp = JSON.parse(fs.readFileSync(inPath, 'utf8'));
const dec = s => new Uint8Array(Buffer.from(s, 'base64'));
const exportsOut = inp.exports.map(e => {
  const masks = {};
  for (const id in e.masks) masks[id] = dec(e.masks[id]);
  return CODEC.buildExport({annotator: e.annotator, exportedAt: e.exportedAt, tileset: inp.tileset, masks,
                            done: e.done, activeSeconds: e.activeSeconds, viewSeconds: e.viewSeconds});
});
const edge = inp.edge.map(s => {
  const m = dec(s), r = CODEC.rleEncode(m), back = CODEC.rleDecode(r, m.length);
  if (!back.every((v, i) => v === m[i])) throw new Error('JS round trip failed');
  return r;
});
let threw = false; try { CODEC.buildExport({annotator: '  ', tileset: inp.tileset, masks: {}}); } catch (e) { threw = true; }
fs.writeFileSync(outPath, JSON.stringify({exports: exportsOut, edge, emptyNameRejected: threw}));
"""


def make_export_specs(masks):
    ids = [t["id"] for t in mlt.TILES]
    ero = {"annotator": "FAKE_eroded1px", "exportedAt": "2026-01-01T00:00:00.000Z",
           "masks": {i: b64(masks[i][0]) for i in ids}, "done": {i: True for i in ids},
           "activeSeconds": {i: 600 for i in ids}, "viewSeconds": {i: {"bse_high": 600} for i in ids}}
    dil_masks = {i: (masks[i][1] if k < 9 else np.zeros_like(masks[i][1])) for k, i in enumerate(ids)}
    dil = {"annotator": "FAKE_dilated1px", "exportedAt": "2026-01-01T00:00:00.000Z",
           "masks": {i: b64(m) for i, m in dil_masks.items()}, "done": {i: k < 8 for k, i in enumerate(ids)},
           "activeSeconds": {i: 300 for i in ids}, "viewSeconds": {}}
    return [ero, dil]


def build_exports_js(codec, tileset, specs, tmp):
    (tmp / "codec.js").write_text(codec, encoding="utf-8")
    (tmp / "runner.js").write_text(NODE_RUNNER, encoding="utf-8")
    slim = {k: v for k, v in tileset.items() if k != "tiles"}
    slim["tiles"] = [{k: v for k, v in t.items() if k != "images"} for t in tileset["tiles"]]
    (tmp / "in.json").write_text(json.dumps({"tileset": slim, "exports": specs,
                                             "edge": [b64(m) for m in edge_cases()]}), encoding="utf-8")
    subprocess.run([NODE, str(tmp / "runner.js"), str(tmp / "codec.js"), str(tmp / "in.json"), str(tmp / "out.json")],
                   check=True)
    return json.loads((tmp / "out.json").read_text(encoding="utf-8"))


def build_exports_py(tileset, specs):
    out = []
    for e in specs:
        tiles = {}
        for k, t in enumerate(tileset["tiles"]):
            m = np.frombuffer(base64.b64decode(e["masks"][t["id"]]), np.uint8)
            tiles[t["id"]] = {"roi": t["roi"], "order": k + 1, "window_rows": t["window_rows"],
                              "window_cols": t["window_cols"], "done": bool(e["done"].get(t["id"])),
                              "labelled_pixels": int(m.sum()), "labelled_fraction": int(m.sum()) / N,
                              "active_seconds": e["activeSeconds"].get(t["id"], 0),
                              "view_seconds": e["viewSeconds"].get(t["id"], {}), "rle": cl.encode_rle(m)}
        out.append({"format": cl.FORMAT, "annotator": e["annotator"], "exported_at": e["exportedAt"],
                    "tile_set_id": tileset["set_id"], "tile_rule": tileset["tile_rule"],
                    "tile_size": tileset["tile_size"], "mask_encoding": cl.ENCODING,
                    "tile_ids": [t["id"] for t in tileset["tiles"]], "tiles": tiles})
    return {"exports": out, "edge": [cl.encode_rle(m) for m in edge_cases()], "emptyNameRejected": True}


def run_all(verbose=False):
    html = build_page()
    script, codec, tileset = page_parts(html)

    # 1. page checks
    imgs = re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html)
    assert len(imgs) == 12 * 4, len(imgs)
    for s in imgs:
        a = np.asarray(Image.open(io.BytesIO(base64.b64decode(s))))
        assert a.shape == (256, 256) and a.dtype == np.uint8 and len(np.unique(a)) > 16  # grey images, not masks
    assert not re.search(r"https?://", html), "page must not reference any URL"
    assert [t["id"] for t in tileset["tiles"]] == [f"T{i:02d}" for i in range(1, 13)]
    rois = sorted(t["roi"] for t in tileset["tiles"])
    assert [t["roi"] for t in tileset["tiles"]] == [str(r) for r in np.random.default_rng(0).permutation(rois)]
    src = (ROOT / "scripts" / "make_label_tiles.py").read_text(encoding="utf-8")
    assert '"labels"' not in src and "cache" not in src, "page builder must not read masks"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if NODE:
            (tmp / "page.js").write_text(script, encoding="utf-8")
            subprocess.run([NODE, "--check", str(tmp / "page.js")], check=True)

        # 2. fake exports through the page's own encoder
        masks = fake_masks()
        specs = make_export_specs(masks)
        res = build_exports_js(codec, tileset, specs, tmp) if NODE else build_exports_py(tileset, specs)
        assert res["emptyNameRejected"]
        for m, r in zip(edge_cases(), res["edge"]):
            assert r == cl.encode_rle(m), "JS and Python RLE differ on an edge case"
            assert np.array_equal(cl.decode_rle(r).ravel(), m.astype(bool))
        paths = []
        for e, spec in zip(res["exports"], specs):
            for tid, rec in e["tiles"].items():
                m = np.frombuffer(base64.b64decode(spec["masks"][tid]), np.uint8)
                assert rec["rle"] == cl.encode_rle(m), f"JS and Python RLE differ on {tid}"
                assert np.array_equal(cl.decode_rle(rec["rle"]).ravel(), m.astype(bool))
            p = tmp / f"{e['annotator']}.json"
            p.write_text(json.dumps(e), encoding="utf-8")
            paths.append(str(p))

        # 3. compare
        out = tmp / "out"
        subprocess.run([PY, str(ROOT / "scripts" / "compare_labels.py"), *paths, "--out", str(out)], check=True,
                       capture_output=not verbose)
        df = pd.read_csv(out / "comparisons.csv", keep_default_na=False, na_values=[""])
        summary = (out / "summary.md").read_text(encoding="utf-8")

    def row(tid, comp, a, b=""):
        r = df[(df.tile_id == tid) & (df.comparison == comp) & (df.a == a) & (df.b.fillna("") == b)]
        assert len(r) == 1, (tid, comp, a, b, len(r))
        return r.iloc[0]

    ids = [t["id"] for t in mlt.TILES]
    common = ids[:8]
    assert sorted(df[df.common_tile].tile_id.unique()) == common
    assert "T09" not in set(df[(df.a == "FAKE_dilated1px")].tile_id), "undone tile must be ignored"
    assert "painted but not marked done, not counted: T09" in summary
    for k, tid in enumerate(ids):
        ero, dil, off = masks[tid]
        r = row(tid, "vs_official", "FAKE_eroded1px", "official")
        assert abs(r.frac_a_pct - 100 * ero.mean()) < 1e-3 and abs(r.frac_b_pct - 100 * off.mean()) < 1e-3
        assert r.diff_pp <= 1e-9  # eroded never larger than official
        if off.any():
            assert abs(r.iou - ero.sum() / off.sum()) < 1e-3  # eroded is a subset of official
        mod = cl.model_mask(mlt.TILES[k])
        rm = row(tid, "vs_official", "model", "official")
        assert abs(rm.frac_a_pct - 100 * mod.mean()) < 1e-3 and abs(rm.iou - cl.iou(mod, off)) < 1e-3
        if k < 8:
            rd = row(tid, "vs_official", "FAKE_dilated1px", "official")
            assert rd.diff_pp >= -1e-9 and abs(rd.iou - off.sum() / dil.sum()) < 1e-3
            rp = row(tid, "person_vs_person", "FAKE_eroded1px", "FAKE_dilated1px")
            assert abs(rp.diff_pp - 100 * (ero.mean() - dil.mean())) < 1e-3
            assert abs(rp.iou - ero.sum() / dil.sum()) < 1e-3
    assert "p-value" not in summary.lower()
    return df, summary, res


def test_end_to_end():
    run_all()


if __name__ == "__main__":
    df, summary, _ = run_all(verbose=True)
    print("node:", NODE or "not found (JS checks skipped)")
    print(summary)
    print("ALL CHECKS PASSED")
