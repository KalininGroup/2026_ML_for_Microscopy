"""Inventory of the full HCCI dataset, read directly from the zip (without extracting).

Usage (from the root):  python -I eval/inventory_full.py data/hcci_full/HCCI_Dataset.zip
Output: results/inventory/{full_inventory.csv, summary.md}
"""

import io
import re
import struct
import sys
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
z = zipfile.ZipFile(sys.argv[1])
names = set(z.namelist())

wb = openpyxl.load_workbook(io.BytesIO(z.read("Metadata_All_Samples.xlsx")), read_only=True, data_only=True)
rows = list(wb.worksheets[0].values)
df = pd.DataFrame(rows[1:], columns=rows[0]).dropna(subset=["File Name"])
df["File Name"] = df["File Name"].astype(int)


def png_hw(member):
    """Height×width from the IHDR header (without decoding the image)."""
    with z.open(member) as f:
        head = f.read(24)
    w, h = struct.unpack(">II", head[16:24])
    return h, w


img, msk, hh, ww = [], [], [], []
for fid in df["File Name"]:
    im, mk = f"Images/{fid}.png", f"Masks/{fid}_Mask.png"
    img.append(im in names)
    msk.append(mk in names)
    h, w = png_hw(im) if im in names else (None, None)
    hh.append(h)
    ww.append(w)
df["has_image"], df["has_mask"], df["height"], df["width"] = img, msk, hh, ww

starter_ids = set(pd.read_csv(ROOT / "starter/data/selection.csv").file_id)
df["in_starter_subset"] = df["File Name"].isin(starter_ids)

listed = set(df["File Name"])
IMG_RE, MSK_RE = re.compile(r"Images/(\d+)\.png"), re.compile(r"Masks/(\d+)_Mask\.png")
orphan_imgs = sorted(int(m[1]) for n in names if (m := IMG_RE.fullmatch(n)) and int(m[1]) not in listed)
orphan_masks = sorted(int(m[1]) for n in names if (m := MSK_RE.fullmatch(n)) and int(m[1]) not in listed)
junk = sorted(n for n in names if n.startswith(("Images/", "Masks/")) and not (IMG_RE.fullmatch(n) or MSK_RE.fullmatch(n)) and not n.endswith("/"))

out = ROOT / "results/inventory"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "full_inventory.csv", index=False)

pairs = df[df.has_image & df.has_mask]
lines = ["# Full HCCI inventory", "",
         f"- Metadata rows: {len(df)}; with image: {df.has_image.sum()}; with mask: {df.has_mask.sum()}; "
         f"**image+mask pairs: {len(pairs)}**",
         f"- Images in the zip without a metadata row: {orphan_imgs}",
         f"- Masks in the zip without a metadata row: {orphan_masks}",
         f"- Other files in Images/ or Masks/ (macOS junk, etc.): {junk}",
         f"- Rows without an image: {df[~df.has_image]['File Name'].tolist()}",
         f"- Rows with an image but no mask: {df[df.has_image & ~df.has_mask]['File Name'].tolist()}",
         ""]


def table(cols, data=pairs):
    t = data.groupby(cols, dropna=False).size().unstack(fill_value=0) if len(cols) > 1 else \
        data.groupby(cols, dropna=False).size().to_frame("n")
    return t.to_markdown()


for title, cols in [
    ("Pairs by specimen (Sample) and microscope", ["Sample", "SEM"]),
    ("Pairs by specimen and detector", ["Sample", "Detector"]),
    ("Pairs by specimen and voltage (V)", ["Sample", "Voltage"]),
    ("Pairs by microscope and voltage", ["SEM", "Voltage"]),
    ("Pairs by microscope and detector", ["SEM", "Detector"]),
    ("Pairs by specimen and etching", ["Sample", "Etching"]),
    ("Pairs by specimen and Kind", ["Sample", "Kind"]),
    ("Pairs by specimen and dwell cat", ["Sample", "Dwell Time cat"]),
    ("Pairs by specimen and magnification", ["Sample", "Magnification"]),
    ("Image size (height×width) by microscope", ["SEM", "height", "width"]),
]:
    lines += [f"## {title}", "", table(cols), ""]
lines += ["## Numeric dwell (s) by microscope", "",
          pairs.groupby(["SEM", "Dwell Time cat"])["Dwell Time"].unique().to_frame().to_markdown(), ""]
(out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
