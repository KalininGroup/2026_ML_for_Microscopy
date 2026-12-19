"""Pair each annotated mask (nxs event2) with the PLAIN .TIF (no annotation tint) and check the alignment.
Writes bm111/cache/<id>.npz (img uint8, mask bool) and bm111/pairs.json.
Usage: .venv/bin/python bm111/prep.py   (from bio-seg/)"""
import json, re
from pathlib import Path
import h5py, numpy as np, tifffile
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parents[1]
DL, OUT = ROOT / "dl_nomad", ROOT / "bm111/cache"
OUT.mkdir(exist_ok=True)
rows = []
for nx in sorted((DL / "TEM_nxs_files").glob("*Basal*.nxs")):
    i = re.match(r"(Os80_IIb_\d+)", nx.name)[1]
    with h5py.File(nx, "r") as h:
        e = h["entry1/measurement"]
        tint = e["event1/image1/image_2d/real"][()]
        mask = e["event2/image1/image_2d/real"][()] > 0
        px = float(np.diff(e["event1/image1/image_2d/axis_i"][()]).mean())
    plain = tifffile.imread(DL / "TEM_TIF_files" / f"{i}.TIF")
    if plain.ndim == 3: plain = plain[..., 0]
    H, W = mask.shape
    crop = plain[:H, :W]
    hp = lambda a: a.astype(np.float32) - ndi.gaussian_filter(a.astype(np.float32), 5)
    shift = phase_cross_correlation(hp(crop), hp(tint), upsample_factor=10)[0]
    far = ~ndi.binary_dilation(mask, iterations=20)
    r_far = float(np.corrcoef(crop[far].astype(float), tint[far].astype(float))[0, 1])
    skel_d = ndi.distance_transform_edt(mask)
    r = dict(id=i, plain=list(plain.shape), mask=list(mask.shape), px_nm=round(px, 3), shift=[float(s) for s in shift],
             r_outside_mask=round(r_far, 4), mask_pct=round(100 * float(mask.mean()), 2), segments=int(ndi.label(mask, np.ones((3, 3)))[1]),
             brush_max_width_px=round(2 * float(skel_d.max()), 1))
    rows.append(r); print(r, flush=True)
    np.savez_compressed(OUT / f"{i}.npz", img=crop, mask=mask)
json.dump(rows, open(ROOT / "bm111/pairs.json", "w"), indent=1)
