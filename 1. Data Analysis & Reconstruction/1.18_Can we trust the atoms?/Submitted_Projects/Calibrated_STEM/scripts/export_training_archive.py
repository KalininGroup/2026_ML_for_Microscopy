"""Export the ParticleLocSeg training archive (dataset.pkl, 6 GB, MD5-verified) to .npy arrays.

Uses the starter's restricted unpickler (only NumPy/pandas constructors). Needs ~12 GB RAM.
Writes data/prepared/train_images.npy and train_gaussian_ground_truths.npy (the heatmap targets).
"""

import numpy as np
from atoms_challenge.download import verify
from atoms_challenge.restricted_pickle import load
from atoms_challenge.sources import SOURCES

from trustatoms.data import ROOT

src = ROOT / "data" / "raw" / "dataset.pkl"
verify(src, SOURCES["training"])
with src.open("rb") as fh:
    d = load(fh, allow_pandas=True)
out = ROOT / "data" / "prepared"
np.save(out / "train_images.npy", np.stack([np.asarray(x, np.float32) for x in d["images"]]))
np.save(out / "train_gaussian_ground_truths.npy", np.stack([np.asarray(x, np.float32) for x in d["gaussian_ground_truths"]]))
np.savez_compressed(out / "train_coords.npz", *[(np.column_stack([f["x"], f["y"]]) * 128).astype(np.float32) for f in d["dataframes"]])
print("exported", len(d["images"]), "training images")
