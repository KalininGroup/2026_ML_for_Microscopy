"""Prepare extra acquisitions (BSE low/high) into arrays + binary carbide masks.

Unit = one field of view: (SEM, Sample, Kind, Etching, Voltage). Low and high dwell images of a
unit must share an identical mask (checked); otherwise the unit is skipped and logged.
Crop: centred square of side min(1024, h, w), same as the starter's convention.
Writes <split>/processed/{images,labels}/*.npy and index.json with pixel size and metadata.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path("../michack3-reliable-sem")
meta = pd.read_excel(ROOT / "data/raw/Metadata_All_Samples.xlsx")
meta = meta[meta.Detector == "BSE"]
CARB = (255, 0, 255)


def run(split):
    base = Path(f"extra/{split}")
    outd = base / "processed"
    (outd / "images").mkdir(parents=True, exist_ok=True)
    (outd / "labels").mkdir(exist_ok=True)
    index, skipped = [], []
    for key, g in meta.groupby(["SEM", "Sample", "Kind", "Etching", "Voltage"]):
        sem, sample, kind, etch, volt = key
        if split == "lockbox" and not sem.startswith("Helios G4"):
            continue
        if split == "dev" and (sem.startswith("Helios G4") or (sem == "Helios NanoLab" and volt == 10000)):
            continue
        rows = {r["Dwell Time cat"]: r for _, r in g.iterrows()}
        if set(rows) != {"low", "high"}:
            skipped.append((key, "missing dwell")); continue
        files = {c: int(r["File Name"]) for c, r in rows.items()}
        if not all((base / f"Images/{f}.png").exists() and (base / f"Masks/{f}_Mask.png").exists() for f in files.values()):
            skipped.append((key, "not downloaded")); continue
        masks = {c: np.asarray(Image.open(base / f"Masks/{f}_Mask.png").convert("RGB")) for c, f in files.items()}
        if not np.array_equal(masks["low"], masks["high"]):
            skipped.append((key, "masks differ low/high")); continue
        ims = {c: np.asarray(Image.open(base / f"Images/{f}.png").convert("L")) for c, f in files.items()}
        h, w = masks["low"].shape[:2]
        if any(im.shape != (h, w) for im in ims.values()):
            skipped.append((key, "frame mismatch")); continue
        side = min(1024, h, w)
        t, l = (h - side) // 2, (w - side) // 2
        sl = np.s_[t:t + side, l:l + side]
        uid = f"{sem.split()[0]}{'G4' if 'G4' in sem else ''}_{sample}_{kind}_{etch}_{volt//1000}kV".replace(" ", "")
        for c, im in ims.items():
            np.save(outd / "images" / f"{uid}__bse_{c}.npy", im[sl])
        lab = np.all(masks["low"] == CARB, axis=-1)[sl]
        np.save(outd / "labels" / f"{uid}.npy", lab)
        index.append(dict(roi=uid, specimen=sample, sem=sem, kind=kind, etching=etch, voltage=int(volt),
                          field=f"{sem}|{sample}|{kind}|{etch}", side=side,
                          views={f"bse_{c}": dict(file_id=files[c], dwell_s=float(rows[c]["Dwell Time"]),
                                                  pixel_um=float(rows[c]["Pixel Size"]) * 1e6) for c in files}))
    (outd / "index.json").write_text(json.dumps(dict(regions=index, skipped=[[list(map(str, k)), why] for k, why in skipped]), indent=1))
    print(split, "prepared", len(index), "units; skipped", len(skipped))
    for k, why in skipped[:15]:
        print("   skip", k, why)


if __name__ == "__main__":
    run(sys.argv[1])
