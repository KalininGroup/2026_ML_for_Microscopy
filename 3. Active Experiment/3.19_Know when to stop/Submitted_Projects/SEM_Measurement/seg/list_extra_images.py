"""Rule 3: lists, per fold, the images from the full dataset used in training that are NOT
in the starter subset. Checks that none belong to the held-out specimen.

Usage: python seg/list_extra_images.py  →  results/inventory/extra_images_by_fold.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
idx = pd.read_csv(ROOT / "data/full/index.csv")
rows = []
for held_out in sorted(idx.Sample.unique()):
    train = idx[idx.Sample != held_out]
    assert held_out not in set(train.Sample)
    extra = train[~train.in_starter_subset]
    rows.append(extra.assign(held_out=held_out, uses_full_frame=True))
    print(f"held-out {held_out}: {len(train)} training images, {len(extra)} extra (non-starter), "
          f"{train.in_starter_subset.sum()} from the starter (full frame)")
out = pd.concat(rows)[["held_out", "file_id", "region", "Sample", "SEM", "Detector", "Voltage", "Dwell Time cat"]]
out.to_csv(ROOT / "results/inventory/extra_images_by_fold.csv", index=False)
