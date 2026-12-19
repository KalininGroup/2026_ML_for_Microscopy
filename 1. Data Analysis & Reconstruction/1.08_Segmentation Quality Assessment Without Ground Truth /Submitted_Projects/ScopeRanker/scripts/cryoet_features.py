"""Ground-truth-free features for the cryoET synaptic-vesicle predictions (3D, binary).
Reads image/ and segmentations/ only; sample_groundtruth/ is never opened here.
  python scripts/cryoet_features.py data/cryoet/CryoET_Synaptic_Vesicle reports/cryoet_real/features.csv
"""
import sys, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from joblib import Parallel, delayed

ST = ndi.generate_binary_structure(3, 1)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def tomogram_features(root, tomo, files):
    img = tifffile.imread(root / "image" / f"{tomo}.tiff").astype(np.float32)
    sd = float(img.std()) + 1e-9
    masks = {f.name: tifffile.imread(f) > 0 for f in files}
    names = list(masks)
    votes = np.zeros(img.shape, np.uint8)
    for m in masks.values():
        votes += m
    k = len(names)
    maj_all = votes * 2 > k
    cl, ncons = ndi.label(maj_all, ST)
    rows = []
    for n in names:
        m = masks[n]
        fg = int(m.sum())
        others = votes - m
        cons = others * 2 >= (k - 1)                      # majority of the other variants
        lab, nc = ndi.label(m, ST)
        sizes = np.bincount(lab.ravel())[1:] if nc else np.array([0])
        small = sizes < 30
        r = {"tomogram": tomo, "variant": n, "file": n, "fg_voxels": fg, "fg_fraction": fg / m.size,
             "n_components": int(nc), "small_component_share": float(small.mean()) if nc else 0.0,
             "noise_voxel_share": float(sizes[small].sum() / max(fg, 1)),
             "consensus_dice": dice(m, cons),
             "mean_pairwise_dice": float(np.mean([dice(m, masks[o]) for o in names if o != n])),
             # voxels claimed by this variant alone / missed by this variant alone
             "solo_fp_share": float((m & (others == 0)).sum() / max(fg, 1)),
             "solo_fn_share": float((~m & (others == k - 1)).sum() / max(int((others == k - 1).sum()), 1))}
        # object level, against the majority of all variants
        if ncons:
            hit = np.unique(cl[m]); hit = hit[hit > 0]
            r["object_recall"] = len(hit) / ncons
        big = np.flatnonzero(~small) + 1
        if len(big):
            touched = np.unique(lab[maj_all]); touched = touched[touched > 0]
            r["object_precision"] = float(np.isin(big, touched).mean())
        # image support: vesicle interior vs a thin shell just outside the mask
        if fg:
            shell = ndi.binary_dilation(m, ST, iterations=2) & ~m
            r["inside_vs_shell"] = float((img[m].mean() - img[shell].mean()) / sd) if shell.any() else np.nan
            r["inside_std"] = float(img[m].std() / sd)
        rows.append(r)
    med = np.median([r["fg_voxels"] for r in rows])
    for r in rows:
        r["log_size_ratio"] = float(np.log(max(r["fg_voxels"], 1) / max(med, 1)))
        r["abs_log_size_ratio"] = abs(r["log_size_ratio"])
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/cryoet/CryoET_Synaptic_Vesicle")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "reports/cryoet_real/features.csv")
    groups = {}
    for f in sorted((root / "segmentations").glob("*.tif*")):
        groups.setdefault(re.match(r"(.+)_pred_", f.name).group(1), []).append(f)
    t = time.time()
    res = Parallel(n_jobs=2, verbose=5)(delayed(tomogram_features)(root, k, v) for k, v in groups.items())
    df = pd.DataFrame([x for rows in res for x in rows])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows from {len(groups)} tomograms -> {out} ({time.time() - t:.0f} s)")
