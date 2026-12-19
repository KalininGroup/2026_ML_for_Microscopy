"""Build the offline labelling page for the P3 human benchmark (carbide area fraction).

Tile rule (fixed in advance; not to be changed in response to model errors):
    One tile per region, for ALL 12 regions (3 specimens x {Detail, Overview} x
    {Nital, Vilella}): the central 256 x 256 window of the 1024 x 1024 crop, i.e. rows
    and columns 384:640. The tiles are shown in one fixed shuffled order:
    numpy.random.default_rng(0).permutation(sorted ROI names). Annotators label in that
    order as far as time allows, at least 6 tiles (T01..T06).

For every tile and each of the four recorded views (bse_low, bse_high, se_low, se_high)
the script writes a PNG, contrast-stretched to the 1st..99th percentile of the full
1024 x 1024 crop of that view, and one self-contained page,
tools/label_tiles/index.html, with every image embedded as base64 (no network access,
no external libraries), so it can be sent by email and opened offline.

The page never contains the official masks: this script does not read
data/processed/labels/ or any model output.

Mask format exported by the page (decoded by scripts/compare_labels.py; the same text is
in the CODEC block of tools/label_tiles/template.html):
    "mask_encoding": "rle-rowmajor-start0". The 256 x 256 binary mask (1 = eutectic
    carbide) is flattened row by row (row 0 first, left to right within a row) and
    stored as a list of run lengths that alternate 0-runs and 1-runs, starting with a
    0-run (which may have length 0). The runs sum to 65536.

Usage:  python scripts/make_label_tiles.py
Writes: tools/label_tiles/tiles/*.png and tools/label_tiles/index.html
"""
import base64
import html as htmlmod
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "processed" / "images"
OUT = ROOT / "tools" / "label_tiles"
TEMPLATE = OUT / "template.html"

SPECIMENS = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
KINDS = ["Detail", "Overview"]
ETCHINGS = ["Nital", "Vilella"]
WIN = (384, 640)  # rows and columns, half-open
TILE = WIN[1] - WIN[0]  # 256
SEED = 0
VIEWS = [
    ("bse_low", "BSE, low dwell"),
    ("bse_high", "BSE, high dwell"),
    ("se_low", "SE, low dwell"),
    ("se_high", "SE, high dwell"),
]
DEFAULT_VIEW = "bse_high"
MIN_TILES = 6

TILE_RULE = (
    "One tile per region for all 12 regions (3 specimens AsCast, Q980_0h_WC, Q980_9h_AC "
    "x Detail/Overview x Nital/Vilella): the central 256 x 256 window (rows and columns "
    "384:640) of the 1024 x 1024 crop, shown in one fixed shuffled order "
    "(numpy default_rng(0).permutation of the sorted ROI names). Label in that order as "
    "far as time allows, at least 6 tiles. Fixed in advance; not chosen from model errors."
)


def _split_roi(roi):
    for s in SPECIMENS:
        if roi.startswith(s + "_"):
            kind, etching = roi[len(s) + 1:].split("_")
            return s, kind, etching
    raise ValueError(roi)


def tile_list():
    """The 12 tiles in labelling order: list of dicts with id, roi, specimen, kind, etching."""
    rois = sorted(f"{s}_{k}_{e}" for s in SPECIMENS for k in KINDS for e in ETCHINGS)
    order = [str(r) for r in np.random.default_rng(SEED).permutation(rois)]
    tiles = []
    for i, roi in enumerate(order, start=1):
        s, k, e = _split_roi(roi)
        tiles.append({"id": f"T{i:02d}", "roi": roi, "specimen": s, "kind": k, "etching": e})
    return tiles


TILES = tile_list()


def stretched_tile(roi, view):
    full = np.load(IMAGES / f"{roi}__{view}.npy")
    assert full.shape == (1024, 1024) and full.dtype == np.uint8, (roi, view, full.shape)
    lo, hi = np.percentile(full.astype(float), [1, 99])
    win = full[WIN[0]:WIN[1], WIN[0]:WIN[1]].astype(float)
    out = np.clip((win - lo) / max(hi - lo, 1e-9), 0, 1)
    return np.round(out * 255).astype(np.uint8)


def png_bytes(a):
    buf = io.BytesIO()
    Image.fromarray(a, mode="L").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def main():
    (OUT / "tiles").mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1()
    page_tiles = []
    for t in TILES:
        images = {}
        for view, _ in VIEWS:
            data = png_bytes(stretched_tile(t["roi"], view))
            (OUT / "tiles" / f"{t['id']}_{t['roi']}__{view}.png").write_bytes(data)
            digest.update(data)
            images[view] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        page_tiles.append({
            **t,
            "window_rows": list(WIN),
            "window_cols": list(WIN),
            "images": images,
        })
    tileset = {
        "set_id": digest.hexdigest()[:12],
        "tile_size": TILE,
        "min_tiles": MIN_TILES,
        "tile_rule": TILE_RULE,
        "default_view": DEFAULT_VIEW,
        "views": [{"key": k, "label": lab} for k, lab in VIEWS],
        "tiles": page_tiles,
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    assert "/*__TILESET__*/null" in html and "{{TILE_RULE}}" in html
    payload = json.dumps(tileset, separators=(",", ":"))
    assert "</" not in payload
    html = html.replace("/*__TILESET__*/null", payload).replace("{{TILE_RULE}}", htmlmod.escape(TILE_RULE))
    (OUT / "index.html").write_text(html, encoding="utf-8", newline="\n")
    size_mb = (OUT / "index.html").stat().st_size / 1e6
    print(f"wrote {len(TILES)} tiles x {len(VIEWS)} views to {OUT / 'tiles'}")
    print(f"wrote {OUT / 'index.html'} ({size_mb:.2f} MB, tile set {tileset['set_id']})")
    for t in TILES:
        print(f"  {t['id']}  {t['roi']}")


if __name__ == "__main__":
    main()
