"""Extracts the 774 pairs from the full HCCI zip to .npy (full frame, no cropping).

Checks: grayscale image, mask with the known palette, same frame as the
mask, and identical carbide mask across all acquisitions of a region.
Does NOT train anything. The held-out specimen is excluded at load time (by `Sample`).

Usage: python -I seg/prepare_full.py data/hcci_full/HCCI_Dataset.zip data/full
Output: <out>/images/<file_id>.npy (uint8), <out>/labels/<region>.npy (bool), <out>/index.csv
"""

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PALETTE = {(0, 0, 255), (0, 255, 255), (255, 0, 255), (135, 100, 65), (0, 255, 0), (255, 255, 0), (247, 148, 29)}
z = zipfile.ZipFile(sys.argv[1])
out = Path(sys.argv[2])
(out / "images").mkdir(parents=True, exist_ok=True)
(out / "labels").mkdir(exist_ok=True)

inv = pd.read_csv(ROOT / "results/inventory/full_inventory.csv")
inv = inv[inv.has_image & inv.has_mask].copy()
inv["region"] = inv.Sample + "_" + inv.Kind + "_" + inv.Etching
allowed = {(r << 16) | (g << 8) | b for r, g, b in PALETTE}
labels, modes = {}, []
for i, row in enumerate(inv.itertuples(), 1):
    fid = int(row._1)
    im = Image.open(io.BytesIO(z.read(f"Images/{fid}.png")))
    modes.append(im.mode)
    a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., :3]
        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])):
            raise ValueError(f"{fid}: RGB image is not gray")
        a = a[..., 0]
    if a.dtype != np.uint8:
        raise ValueError(f"{fid}: dtype {a.dtype}")
    rgb = np.asarray(Image.open(io.BytesIO(z.read(f"Masks/{fid}_Mask.png"))).convert("RGB"))
    if rgb.shape[:2] != a.shape:
        raise ValueError(f"{fid}: image frame {a.shape} != mask {rgb.shape[:2]}")
    packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    if not set(np.unique(packed)) <= allowed:
        raise ValueError(f"{fid}: unknown mask colors")
    carb = np.all(rgb == (255, 0, 255), axis=-1)
    if row.region in labels:
        if not np.array_equal(labels[row.region], carb):
            raise ValueError(f"{fid}: different mask within {row.region}")
    else:
        labels[row.region] = carb
        np.save(out / "labels" / f"{row.region}.npy", carb)
    np.save(out / "images" / f"{fid}.npy", a)
    if i % 50 == 0:
        print(f"[{i}/{len(inv)}]", flush=True)
inv["png_mode"] = modes
cols = ["File Name", "region", "Sample", "Kind", "Etching", "SEM", "Detector", "Voltage",
        "Dwell Time", "Dwell Time cat", "height", "width", "in_starter_subset", "png_mode"]
inv[cols].rename(columns={"File Name": "file_id"}).to_csv(out / "index.csv", index=False)
print(f"OK: {len(inv)} images, {len(labels)} regions, PNG modes {sorted(set(modes))}")
