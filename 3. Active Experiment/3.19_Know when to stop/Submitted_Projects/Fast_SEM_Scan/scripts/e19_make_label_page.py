"""Build the offline E19 labelling page, tools/label_new_metal/index.html.

The eight prepared 2048 x 2048 images (data/e19/prepared/, see scripts/e19_prepare.py) are
embedded as grey JPEGs for display only, in the fixed page order of results/e19_new_metal/prepared.csv,
under neutral names (Image 1 .. Image 8). The page never contains file names, conditions, model
output or any automatic draft. The masks the page exports are 2048 x 2048, one value per pixel of
the prepared PNG; each image record carries the SHA-256 of that PNG so labels cannot be matched
to the wrong image (checked by scripts/e19_labels.py).

Usage:  python scripts/e19_make_label_page.py [--quality 92] [--max-mb 24]
Writes: tools/label_new_metal/index.html
"""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PREPARED_CSV = ROOT / "results" / "e19_new_metal" / "prepared.csv"
PAGE_DIR = ROOT / "tools" / "label_new_metal"
TEMPLATE = PAGE_DIR / "template.html"
SIDE = 2048


def jpeg_bytes(a, quality):
    buf = io.BytesIO()
    Image.fromarray(a, mode="L").save(buf, format="JPEG", quality=quality, optimize=True, subsampling=0)
    return buf.getvalue()


def build(quality):
    rows = sorted(csv.DictReader(open(PREPARED_CSV, encoding="utf-8")), key=lambda r: int(r["page_id"][3:]))
    images = []
    for r in rows:
        path = ROOT / r["prepared_file"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != r["prepared_sha256"]:
            raise SystemExit(f"{path.name} does not match prepared.csv")
        a = np.asarray(Image.open(io.BytesIO(data)))
        if a.shape != (SIDE, SIDE) or a.dtype != np.uint8:
            raise SystemExit(f"{path.name}: unexpected {a.shape} {a.dtype}")
        jpg = jpeg_bytes(a, quality)
        images.append({
            "id": r["page_id"], "name": r["page_name"], "image_sha256": r["prepared_sha256"],
            "display_sha256": hashlib.sha256(jpg).hexdigest(),
            "src": "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii"),
        })
    set_id = hashlib.sha256("".join(i["image_sha256"] for i in images).encode()).hexdigest()[:12]
    page = {"set_id": set_id, "width": SIDE, "height": SIDE, "pixel_nm": 19.2, "images": images}
    html = TEMPLATE.read_text(encoding="utf-8")
    assert html.count("/*__PAGE__*/null") == 1
    payload = json.dumps(page, separators=(",", ":"))
    assert "</" not in payload
    return html.replace("/*__PAGE__*/null", payload), set_id


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--max-mb", type=float, default=24.0)
    args = ap.parse_args()
    q = args.quality
    while True:
        html, set_id = build(q)
        mb = len(html.encode("utf-8")) / 1e6
        if mb <= args.max_mb or q <= 80:
            break
        q -= 2
    out = PAGE_DIR / "index.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({mb:.1f} MB, JPEG quality {q}, image set {set_id})")


if __name__ == "__main__":
    main()
