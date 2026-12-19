"""Is the full dataset the same 12 regions? Group by (Sample, Kind, Etching)
and compare the binary carbide mask (magenta) across all of their acquisitions.

Usage: python -I eval/inventory_regions.py data/hcci_full/HCCI_Dataset.zip
"""
import hashlib, io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
z = zipfile.ZipFile(sys.argv[1])
inv = pd.read_csv(ROOT / "results/inventory/full_inventory.csv")
inv = inv[inv.has_image & inv.has_mask].copy()
inv["region"] = inv.Sample + "_" + inv.Kind + "_" + inv.Etching
hashes, fracs = [], []
for fid in inv["File Name"]:
    rgb = np.asarray(Image.open(io.BytesIO(z.read(f"Masks/{fid}_Mask.png"))).convert("RGB"))
    carb = np.all(rgb == (255, 0, 255), axis=-1)
    hashes.append(hashlib.sha1(np.packbits(carb).tobytes() + str(carb.shape).encode()).hexdigest()[:10])
    fracs.append(float(carb.mean()))
inv["carb_mask_sha1"], inv["carb_frac_full"] = hashes, fracs
inv.to_csv(ROOT / "results/inventory/full_inventory_regions.csv", index=False)
g = inv.groupby("region").agg(n=("File Name", "size"), n_mask_variants=("carb_mask_sha1", "nunique"),
                              hw=("height", lambda s: sorted({f"{h}x{w}" for h, w in zip(s, inv.loc[s.index, "width"])})),
                              frac_min=("carb_frac_full", "min"), frac_max=("carb_frac_full", "max"),
                              n_sem=("SEM", "nunique"), n_volt=("Voltage", "nunique"), n_det=("Detector", "nunique"))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(g)
print(inv.groupby(["region", "SEM", "Voltage"]).size().unstack([1, 2]).fillna(0).astype(int).iloc[:3])
