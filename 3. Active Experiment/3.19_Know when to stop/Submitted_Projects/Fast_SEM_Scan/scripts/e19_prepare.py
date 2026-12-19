"""E19: prepare the eight fetched images for labelling and for the frozen models.

Steps (logs/e19_choices_before_run.md, "Preparation"): cut off the info bar, resize from the
file's own pixel size to 19.2 nm/px by area averaging, keep the central 2048 x 2048 px square,
save as an 8-bit grey PNG. No other processing (no contrast stretch, no filtering).

Pixel size: read from the FEI metadata (TIFF tag 34682, [Scan] PixelWidth and PixelHeight) and
checked against [EBeam] HFW / [Image] ResolutionX and VFW / ResolutionY (must agree within 0.5 %).
Info bar: the image part is the first [Image] ResolutionY rows; the check requires the next row
to be one flat grey level and most of the bar below it to be black, as on the FEI data bar,
and the rows just above to be ordinary image rows (not flat).

The page order (Image 1..8, used only by the labelling page) is fixed here by rule:
numpy default_rng(19) permutations of rows 1..8, the first one whose first four images include
a 26 % Cr 980 C 6 h image (row 1 or 2), the 26 % Cr 980 C 0 h image (row 3), a 16 % Cr image
(row 6, 7 or 8) and an 800 or 900 C image (row 4, 5 or 8). Chosen without opening any image.

Usage:  python scripts/e19_prepare.py [--bar-dir DIR]
Reads:  results/e19_new_metal/manifest.csv, data/e19/raw/*.zip
Writes: data/e19/prepared/*.png, results/e19_new_metal/prepared.csv
"""
import argparse
import csv
import hashlib
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results" / "e19_new_metal" / "manifest.csv"
PREPARED_CSV = ROOT / "results" / "e19_new_metal" / "prepared.csv"
OUT = ROOT / "data" / "e19" / "prepared"
TARGET_NM = 19.2
SIDE = 2048
ORDER_SEED = 19


def page_order(seed=ORDER_SEED):
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        perm = [int(r) for r in rng.permutation(np.arange(1, 9))]
        first = set(perm[:4])
        if first & {1, 2} and 3 in first and first & {6, 7, 8} and first & {4, 5, 8}:
            return perm
    raise RuntimeError("no order found")


def read_tiff(raw_zip, member_sha256):
    with zipfile.ZipFile(raw_zip) as z:
        info = z.infolist()[0]
        data = z.read(info)  # zipfile checks the CRC-32
    sha = hashlib.sha256(data).hexdigest()
    if sha != member_sha256:
        raise ValueError(f"{raw_zip.name}: SHA-256 {sha} does not match the manifest")
    with tifffile.TiffFile(io.BytesIO(data)) as t:
        arr = t.pages[0].asarray()
        md = t.fei_metadata
    return arr, md


def to_grey(arr):
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[..., :3]
        if (rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 0] == rgb[..., 2]).all():
            return np.ascontiguousarray(rgb[..., 0])
        raise ValueError("colour channels differ; not a plain grey SEM image")
    raise ValueError(f"unexpected array shape {arr.shape}")


def pixel_size(md, shape):
    scan, ebeam, img = md["Scan"], md["EBeam"], md["Image"]
    pw, ph = float(scan["PixelWidth"]), float(scan["PixelHeight"])
    resx, resy = int(img["ResolutionX"]), int(img["ResolutionY"])
    hfw, vfw = float(ebeam["HFW"]), float(ebeam["VFW"])
    if abs(pw - ph) / pw > 0.005:
        raise ValueError(f"pixels not square: {pw} x {ph}")
    if abs(hfw / resx - pw) / pw > 0.005 or abs(vfw / resy - ph) / ph > 0.005:
        raise ValueError(f"PixelWidth {pw} disagrees with HFW/ResolutionX {hfw / resx}")
    if shape[1] != resx or shape[0] < resy:
        raise ValueError(f"array {shape} does not fit ResolutionX/Y {resx} x {resy}")
    return pw * 1e9, resx, resy, hfw * 1e6


def check_bar(g, resy):
    """Row resy must start the FEI data bar; rows above must be image."""
    if g.shape[0] == resy:
        return "no bar"
    line = g[resy]
    below = g[resy + 1:]
    above = g[max(0, resy - 5):resy]
    if line.std() > 1.0:
        raise ValueError(f"row {resy} is not the flat line that starts the data bar")
    if (below < 30).mean() < 0.6:
        raise ValueError("the data bar below row ResolutionY is not mostly black")
    if min(r.std() for r in above) < 2.0:
        raise ValueError("a flat row just above ResolutionY: the bar may start earlier")
    return f"bar starts at row {resy}: flat line {line.mean():.0f}, {100 * (below < 30).mean():.0f} % black below"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bar-dir", type=Path, help="also save each info bar strip here, for a visual check")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    order = page_order()
    page_of = {row: k + 1 for k, row in enumerate(order)}
    out_rows = []
    for r in rows:
        row = int(r["row"])
        arr, md = read_tiff(ROOT / r["raw_file"], r["member_sha256"])
        g = to_grey(arr)
        del arr
        px_nm, resx, resy, hfw_um = pixel_size(md, g.shape)
        bar_note = check_bar(g, resy)
        if args.bar_dir:
            args.bar_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(g[resy:]).save(args.bar_dir / f"bar_r{row}.png")
        img = g[:resy].astype(np.float32)
        del g
        scale = px_nm / TARGET_NM
        new_w, new_h = round(resx * scale), round(resy * scale)
        small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        del img
        if new_w < SIDE or new_h < SIDE:
            raise ValueError(f"row {row}: resized image {new_w} x {new_h} is smaller than {SIDE}")
        r0, c0 = (new_h - SIDE) // 2, (new_w - SIDE) // 2
        crop = np.clip(np.rint(small[r0:r0 + SIDE, c0:c0 + SIDE]), 0, 255).astype(np.uint8)
        del small
        alloy = r["alloy"].replace(" % ", "").replace(" ", "")
        name = f"e19_r{row}_{alloy}_{r['condition_key']}.png"
        path = OUT / name
        Image.fromarray(crop, mode="L").save(path, format="PNG", optimize=True)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        eff_x, eff_y = resx * px_nm / new_w, resy * px_nm / new_h
        out_rows.append({
            "row": row, "page_id": f"img{page_of[row]}", "page_name": f"Image {page_of[row]}",
            "prepared_file": path.relative_to(ROOT).as_posix(), "prepared_sha256": sha,
            "source_member_sha256": r["member_sha256"], "source_pixel_nm": round(px_nm, 4),
            "pixel_size_check": f"PixelWidth = PixelHeight = HFW/ResolutionX = VFW/ResolutionY within 0.5 %; HFW {hfw_um:.2f} um",
            "info_bar": bar_note, "image_rows_kept": resy, "image_cols_kept": resx,
            "resized_w": new_w, "resized_h": new_h, "effective_nm_x": round(eff_x, 4), "effective_nm_y": round(eff_y, 4),
            "crop_row0": r0, "crop_col0": c0, "crop_side": SIDE,
            "crop_um": round(SIDE * TARGET_NM / 1000, 2),
            "resize": "cv2.INTER_AREA on float32, rounded to uint8",
        })
        print(f"row {row} -> {name}  ({page_of[row]}): {px_nm:.2f} nm/px, {resx}x{resy} -> {new_w}x{new_h}, "
              f"crop at ({r0}, {c0}); {bar_note}", flush=True)
    out_rows.sort(key=lambda d: d["row"])
    with open(PREPARED_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"page order (rows): {order}")
    print(f"wrote {PREPARED_CSV}")


if __name__ == "__main__":
    main()
