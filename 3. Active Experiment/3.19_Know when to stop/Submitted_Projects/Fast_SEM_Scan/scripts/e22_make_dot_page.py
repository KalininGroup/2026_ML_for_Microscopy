"""E22: build the offline point-count page, tools/dot_check/index.html, and the dot list.

Choices fixed before this was written: logs/e22_choices_before_run.md (not changed here).

    .venv/Scripts/python.exe -I scripts/e22_make_dot_page.py

Images: every row of results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv with tau 2.5 and decision
"abstain" (8 rows). The row's "item" is "<fast file id>+<slow file id>" (scripts/e12_seed_agreement_rule.py,
load_other_fast_bse); this is checked against results/other_sem/roi_results.csv (BSE, dwell "low" then "high",
same instrument, field, frame and crop). The page shows the SLOW image of the pair.

Frame: as in E12 and scripts/other_sem_eval.py, the registered frame is used as is (resized = False for all 16
files) and the scored area is the central 1024 x 1024 crop (the starter's rule, top = (h - 1024) // 2,
left = (w - 1024) // 2), which equals crop_top/crop_left in roi_results.csv. The page shows exactly that crop,
one screen value per pixel (lossless PNG), so dot (x, y) on the page is pixel (x, y) of the scored crop, of the
official label crop and of the E12 fused maps (which live on the fast image's grid of the same frame).

Dots, as the choices file fixes them, with these details it leaves open:
- One random generator, numpy default_rng(22). First the page order: the 8 rows in the order of the E12 file
  are permuted by rng.permutation(8); page image k is row order[k - 1].
- Then, for page images 1..8 in turn, one offset (ox, oy) = rng.uniform(0, 102.4, size=2) (x first).
- Cell = 1024 / 10 = 102.4 px. Dot (col i, row j), i, j = 0..9: x = floor(ox + 102.4 i), y = floor(oy + 102.4 j),
  so every dot is a pixel inside the crop. Dots are numbered 1..100 row by row (top row first, left to right).

Writes tools/dot_check/index.html (from tools/dot_check/template.html), results/e22_dot_check/dots.csv
(image, dot, x, y) and results/e22_dot_check/images.csv (which file each page image is; never on the page).
The page holds only "Image 1".."Image 8", the pixels and the dots: no file, field or instrument name and no
number from any model or label. leak_problems() checks this and the build stops if anything is found.
Untrusted downloaded PNGs are opened only as images, after their SHA-256 is checked against downloads.csv.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
E12_ROWS = ROOT / "results" / "e12_seed_agreement_rule" / "other_sem_fast_bse_rows.csv"
ROI_RESULTS = ROOT / "results" / "other_sem" / "roi_results.csv"
DOWNLOADS = ROOT / "results" / "other_sem" / "downloads.csv"
RAW_IMAGES = ROOT / "data" / "other_sem" / "raw" / "Images"
PAGE_DIR = ROOT / "tools" / "dot_check"
TEMPLATE = PAGE_DIR / "template.html"
PAGE = PAGE_DIR / "index.html"
OUT = ROOT / "results" / "e22_dot_check"
DOTS_CSV = OUT / "dots.csv"
IMAGES_CSV = OUT / "images.csv"

TAU = 2.5
SEED = 22
N_IMAGES = 8
CROP = 1024
GRID = 10
CELL = CROP / GRID
DOTS_PER_IMAGE = GRID * GRID
PLACEHOLDER = "/*__PAGE__*/null"
IMAGES_FIELDS = ("image", "item", "fast_file_id", "slow_file_id", "sem", "specimen", "roi", "frame_h", "frame_w",
                 "crop_top", "crop_left", "crop_h", "crop_w", "offset_x", "offset_y", "slow_file_sha256",
                 "crop_sha256", "png_sha256")


# ---------------------------------------------------------------- inputs


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def select_rows(e12_rows_csv=E12_ROWS) -> list[dict]:
    """The rows where the rule gave no answer at tau 2.5, in the order of the E12 file."""
    rows = [r for r in read_csv(e12_rows_csv) if float(r["tau_pp"]) == TAU and r["decision"] == "abstain"]
    if len(rows) != N_IMAGES:
        raise SystemExit(f"expected {N_IMAGES} abstain rows at tau {TAU}, got {len(rows)}")
    for r in rows:
        if r["stage"] != "2" or r["slow_scan"] != "True" or r["accepted"] != "False":
            raise SystemExit(f"row {r['item']}: not a stage-2 abstain after the slow scan")
        if not re.fullmatch(r"\d+\+\d+", r["item"]):
            raise SystemExit(f"row item {r['item']!r} is not '<fast id>+<slow id>'")
    return rows


def split_item(item: str) -> tuple[int, int]:
    fast, slow = item.split("+")
    return int(fast), int(slow)


def file_meta(roi_results_csv=ROI_RESULTS) -> dict:
    """file id -> seed-0 row of roi_results.csv (every seed's row must agree on the frame and crop)."""
    out: dict[int, dict] = {}
    keys = ("sem", "detector", "dwell_cat", "specimen", "fold", "roi", "resized", "frame_h", "frame_w",
            "crop_top", "crop_left", "crop_h", "crop_w")
    for r in read_csv(roi_results_csv):
        fid = int(r["file_id"])
        if fid in out:
            if any(out[fid][k] != r[k] for k in keys):
                raise SystemExit(f"file {fid}: seeds disagree on {keys}")
        else:
            out[fid] = r
    return out


def check_pair(row: dict, meta: dict) -> dict:
    """Which id is fast and which is slow, and the frame and crop E12 scored."""
    fast, slow = split_item(row["item"])
    f, s = meta[fast], meta[slow]
    if not (f["detector"] == s["detector"] == "BSE" and f["dwell_cat"] == "low" and s["dwell_cat"] == "high"):
        raise SystemExit(f"{row['item']}: expected fast BSE (low dwell) + slow BSE (high dwell)")
    same = ("sem", "specimen", "fold", "roi", "resized", "frame_h", "frame_w", "crop_top", "crop_left",
            "crop_h", "crop_w")
    if any(f[k] != s[k] for k in same):
        raise SystemExit(f"{row['item']}: fast and slow differ in frame or crop")
    if (f["sem"], f["roi"], f["specimen"]) != (row["sem"], row["roi"], row["specimen"]):
        raise SystemExit(f"{row['item']}: E12 row and roi_results.csv disagree")
    if f["resized"] != "False":
        raise SystemExit(f"{row['item']}: resized frame; this page expects the registered frame as is")
    h, w = int(f["frame_h"]), int(f["frame_w"])
    top, left, ch, cw = (int(f[k]) for k in ("crop_top", "crop_left", "crop_h", "crop_w"))
    if (ch, cw) != (CROP, CROP) or (top, left) != ((h - CROP) // 2, (w - CROP) // 2):
        raise SystemExit(f"{row['item']}: crop {top, left, ch, cw} is not the central {CROP} crop of {h} x {w}")
    return {"item": row["item"], "fast_file_id": fast, "slow_file_id": slow, "sem": f["sem"],
            "specimen": f["specimen"], "roi": f["roi"], "frame_h": h, "frame_w": w,
            "crop_top": top, "crop_left": left, "crop_h": ch, "crop_w": cw}


def download_sha(downloads_csv=DOWNLOADS) -> dict:
    return {(int(r["file_id"]), r["kind"]): r["sha256"] for r in read_csv(downloads_csv)}


def load_gray(data: bytes) -> np.ndarray:
    """uint8 grey image; RGB(A) is accepted only if the three colour channels are equal (as other_sem_eval)."""
    with Image.open(io.BytesIO(data)) as im:
        a = np.asarray(im)
    if a.dtype != np.uint8:
        raise SystemExit(f"image dtype {a.dtype}, expected uint8")
    if a.ndim == 2:
        return a
    if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])):
        raise SystemExit("not a grey image stored as RGB(A)")
    return np.ascontiguousarray(a[..., 0])


def slow_crop(pair: dict, shas: dict, raw_dir=RAW_IMAGES) -> tuple[np.ndarray, str]:
    """The scored crop of the slow image, after the file's SHA-256 is checked against downloads.csv."""
    fid = pair["slow_file_id"]
    data = (Path(raw_dir) / f"{fid}.png").read_bytes()
    sha = sha256_hex(data)
    if sha != shas[(fid, "image")]:
        raise SystemExit(f"slow image {fid}: SHA-256 does not match downloads.csv")
    img = load_gray(data)
    if img.shape != (pair["frame_h"], pair["frame_w"]):
        raise SystemExit(f"slow image {fid}: frame {img.shape} != {pair['frame_h']} x {pair['frame_w']}")
    t, l = pair["crop_top"], pair["crop_left"]
    return np.ascontiguousarray(img[t:t + CROP, l:l + CROP]), sha


# ---------------------------------------------------------------- order and dots


def order_and_offsets(seed: int = SEED, n: int = N_IMAGES) -> tuple[list[int], list[tuple[float, float]]]:
    """Page order (indices into the E12 rows) and one grid offset per page image, from one generator."""
    rng = np.random.default_rng(seed)
    order = [int(i) for i in rng.permutation(n)]
    offsets = [tuple(float(v) for v in rng.uniform(0.0, CELL, size=2)) for _ in range(n)]
    return order, offsets


def grid_dots(ox: float, oy: float) -> list[tuple[int, int, int]]:
    """(dot number, x, y) for the 10 x 10 grid shifted by (ox, oy); numbered row by row from 1."""
    out = []
    for j in range(GRID):
        for i in range(GRID):
            x, y = math.floor(ox + CELL * i), math.floor(oy + CELL * j)
            if not (0 <= x < CROP and 0 <= y < CROP):
                raise ValueError(f"dot outside the crop: {x}, {y}")
            out.append((j * GRID + i + 1, x, y))
    return out


def all_dots(offsets) -> list[dict]:
    return [{"image": k + 1, "dot": d, "x": x, "y": y}
            for k, (ox, oy) in enumerate(offsets) for d, x, y in grid_dots(ox, oy)]


def page_set_id(png_shas: list[str], dots: list[dict]) -> str:
    """Short id of this exact page (images and dots); the export carries it and the scorer recomputes it."""
    per = [[sha, [[d["x"], d["y"]] for d in dots if d["image"] == k + 1]] for k, sha in enumerate(png_shas)]
    return sha256_hex(json.dumps(per, separators=(",", ":")).encode())[:12]


# ---------------------------------------------------------------- page


def png_bytes(a: np.ndarray) -> bytes:
    """Lossless grey PNG with no text or colour chunks (only IHDR, IDAT, IEND)."""
    buf = io.BytesIO()
    Image.fromarray(a, mode="L").save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    bad = [c for c in png_chunks(data) if c not in ("IHDR", "IDAT", "IEND")]
    if bad:
        raise SystemExit(f"unexpected PNG chunks {bad}")
    return data


def png_chunks(data: bytes) -> list[str]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    out, pos = [], 8
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        out.append(data[pos + 4:pos + 8].decode("latin-1"))
        pos += 12 + n
    return out


DATA_URI = re.compile(r"data:image/png;base64,[A-Za-z0-9+/=]+")
DOT_LIST = re.compile(r'"dots":\[\[[0-9,\[\]]*\]\]')  # dot pixel positions (also in dots.csv), not names
# Searched case-insensitively anywhere outside the image data and the dot list:
FORBIDDEN_TEXT = ("ascast", "as-cast", "as cast", "q980", "0h_wc", "9h_ac", "vilella", "nital", "overview",
                  "vega", "zeiss", "gemini", "helios", "pfib", "nanolab", "tescan", "official", "reference",
                  "predict", "fraction", "estimate", "abstain", "other_sem", "_mask", ".npy", "http:", "https:",
                  "file:", "<link", "@import", "src=\"", "src='")
# Searched as whole words (not inside a longer word or a hex string):
FORBIDDEN_WORDS = ("detail", "model", "models", "mask", "masks", "seed", "seeds", "tau", "fused", "fusion",
                   "e12", "e22_score")


def leak_problems(html: str, rows: list[dict] | None = None) -> list[str]:
    """Anything on the page (outside the embedded image data) that could tell which file, field, instrument
    or answer an image is. rows: the E12 rows of the 8 images (their ids and numbers are searched for)."""
    text = DOT_LIST.sub('"dots":[]', DATA_URI.sub("data:image/png;base64,", html))
    low = text.lower()
    found = [f"text {w!r}" for w in FORBIDDEN_TEXT if w in low]
    found += [f"word {w!r}" for w in FORBIDDEN_WORDS if re.search(rf"(?<![0-9a-z_]){re.escape(w)}(?![0-9a-z_])", low)]
    if re.search(r"(?<![0-9a-z_.])url\(", low):  # a CSS url(...) could load something; objectURL( is fine
        found.append("css url(")
    for r in rows or []:
        for fid in split_item(r["item"]):
            if re.search(rf"(?<![0-9A-Za-z.]){fid}(?![0-9A-Za-z])", text):
                found.append(f"file id {fid}")
        for key in ("reference_fraction", "final_estimate", "fast_estimate", "fused_estimate"):
            v = float(r[key])
            for s in (f"{v:.3f}", f"{v:.4f}", f"{100 * v:.1f}", f"{100 * v:.2f}"):
                if re.search(rf"(?<![0-9]){re.escape(s)}(?![0-9])", text):
                    found.append(f"{key} {s}")
        for key in ("roi", "specimen", "sem"):
            if r[key].lower() in low:
                found.append(f"{key} {r[key]!r}")
    for uri in DATA_URI.findall(html):
        try:
            chunks = png_chunks(base64.b64decode(uri.split(",", 1)[1], validate=True))
        except (ValueError, struct.error) as err:  # binascii.Error is a ValueError
            found.append(f"embedded image is not a plain PNG ({err})")
            continue
        if any(c not in ("IHDR", "IDAT", "IEND") for c in chunks):
            found.append(f"PNG chunks {chunks}")
    return found


def build_page(images: list[dict], dots: list[dict], set_id: str, template=TEMPLATE) -> str:
    page = {"set_id": set_id, "width": CROP, "height": CROP, "dots_per_image": DOTS_PER_IMAGE, "images": [
        {"image": k + 1, "name": f"Image {k + 1}", "png_sha256": im["png_sha256"], "src": im["src"],
         "dots": [[d["x"], d["y"]] for d in dots if d["image"] == k + 1]} for k, im in enumerate(images)]}
    html = Path(template).read_text(encoding="utf-8")
    if html.count(PLACEHOLDER) != 1:
        raise SystemExit(f"{template}: expected one {PLACEHOLDER}")
    payload = json.dumps(page, separators=(",", ":"))
    if "</" in payload:
        raise SystemExit("payload would close the script element")
    return html.replace(PLACEHOLDER, payload)


def write_csv(path: Path, rows: list[dict], fields) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(fields), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in fields})
    return buf.getvalue().encode("utf-8")


def save_fixed(path: Path, data: bytes, force: bool) -> str:
    """Write a fixed file; an existing different copy is kept unless --force (marks may refer to it)."""
    if path.exists() and path.read_bytes() != data and not force:
        raise SystemExit(f"{path} exists and differs from what this build would write; use --force to replace")
    state = "unchanged" if path.exists() and path.read_bytes() == data else "written"
    path.write_bytes(data)
    return state


def build(force: bool = False) -> dict:
    rows = select_rows()
    meta = file_meta()
    pairs = [check_pair(r, meta) for r in rows]
    shas = download_sha()
    order, offsets = order_and_offsets()
    images, key = [], []
    for k, idx in enumerate(order):
        pair, row = pairs[idx], rows[idx]
        crop, file_sha = slow_crop(pair, shas)
        png = png_bytes(crop)
        back = np.asarray(Image.open(io.BytesIO(png)))
        if back.shape != (CROP, CROP) or not np.array_equal(back, crop):
            raise SystemExit(f"page image {k + 1}: PNG does not give back the crop")
        images.append({"png_sha256": sha256_hex(png),
                       "src": "data:image/png;base64," + base64.b64encode(png).decode("ascii")})
        key.append({"image": k + 1, **pair, "offset_x": repr(offsets[k][0]), "offset_y": repr(offsets[k][1]),
                    "slow_file_sha256": file_sha, "crop_sha256": sha256_hex(crop.tobytes()),
                    "png_sha256": images[-1]["png_sha256"]})
        if pair["item"] != row["item"]:
            raise SystemExit("internal order mismatch")
    dots = all_dots(offsets)
    set_id = page_set_id([im["png_sha256"] for im in images], dots)
    html = build_page(images, dots, set_id)
    problems = leak_problems(html, rows)
    if problems:
        raise SystemExit("the page would leak: " + "; ".join(problems))
    OUT.mkdir(parents=True, exist_ok=True)
    states = {
        "dots.csv": save_fixed(DOTS_CSV, write_csv(DOTS_CSV, dots, ("image", "dot", "x", "y")), force),
        "images.csv": save_fixed(IMAGES_CSV, write_csv(IMAGES_CSV, key, IMAGES_FIELDS), force),
    }
    PAGE.write_text(html, encoding="utf-8", newline="\n")
    return {"set_id": set_id, "page_bytes": PAGE.stat().st_size, "states": states, "n_dots": len(dots)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="replace dots.csv / images.csv if they differ")
    a = ap.parse_args(argv)
    info = build(force=a.force)
    print(f"wrote {PAGE} ({info['page_bytes'] / 1e6:.2f} MB, page set {info['set_id']}); "
          f"{DOTS_CSV} ({info['n_dots']} dots, {info['states']['dots.csv']}); "
          f"{IMAGES_CSV} ({info['states']['images.csv']}). Leak check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
