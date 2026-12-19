import json
import os
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt

# --- settings ---
DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
DATA = "data/"
OUT = "preds/baseline/"
ITERS = 400
STD_A = 0.02          # std floor, fraction of observed data range
STD_B = 0.03          # std growth per sqrt(px) of distance to the nearest observed pixel

os.makedirs(OUT, exist_ok=True)
cross = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]])
for ds in DATASETS:
    z = np.load(DATA + ds + ".npz")
    ids = sorted({k.rsplit("__", 1)[0] for k in z.files})
    payload = {}
    for sid in ids:
        img = z[sid + "__masked"].astype(float)
        miss = z[sid + "__mask"].astype(bool)
        obs = ~miss
        rng = np.nanmax(img) - np.nanmin(img)
        # harmonic (Laplace) fill, observed pixels held fixed
        f = np.where(obs, img, np.nanmean(img))
        for it in range(ITERS):
            g = convolve(f, cross, mode="reflect")
            f = np.where(obs, img, g)
        dist = distance_transform_edt(miss)
        std = rng * (STD_A + STD_B * np.sqrt(dist))
        payload[sid + "__mean"] = f[miss].astype(np.float32)
        payload[sid + "__std"] = std[miss].astype(np.float32)
    np.savez_compressed(OUT + ds + ".npz", **payload)
    print(ds, len(ids), os.path.getsize(OUT + ds + ".npz") // 1000, "kB")
