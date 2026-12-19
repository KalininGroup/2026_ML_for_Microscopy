"""Outlines of packed grains with SAM 2.1, a pretrained network; we did not train it.

The picture is enlarged until neighbours are 60 pixels apart, then cut into tiles. The outlines of the two wire images are stored in cache/, so the
network, its weights and a GPU are needed only for other images. Code: https://github.com/facebookresearch/sam2 . Weights (Apache 2.0):
https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt ; give their path in SAM2_WEIGHTS.
"""

import hashlib, os, pathlib, numpy as np
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).parent
WEIGHTS = os.environ.get("SAM2_WEIGHTS", "sam2.1_hiera_large.pt")
TILE, STEP, WANTED = 1000, 750, 60
_net = {}


def _masks(img):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator as A

    if "g" not in _net:
        m = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", WEIGHTS, device="cuda", apply_postprocessing=False)
        _net["g"] = A(
            m,
            points_per_side=32,
            points_per_batch=128,
            pred_iou_thresh=0.7,
            stability_score_thresh=0.85,
            crop_n_layers=1,
            crop_n_points_downscale_factor=1,
            box_nms_thresh=0.7,
            min_mask_region_area=0,
        )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        return _net["g"].generate(img)


def grains(a, area, sp):
    """a: picture in 0..1. Returns a label image on the same grid. Results are kept in cache/, so a machine without a GPU can repeat the run."""
    key = hashlib.sha256((a * 255).astype("u1").tobytes() + area.tobytes() + str(sp).encode()).hexdigest()[:16]
    f = HERE / "cache" / f"sam_{key}.npz"
    if f.exists():
        return np.load(f)["lab"], "SAM 2.1, stored result"
    z = max(1.0, WANTED / sp)
    big = np.clip(ndi.zoom(a, z, order=1, grid_mode=True, mode="nearest"), 0, 1)
    n, w = big.shape
    img = (np.dstack([big] * 3) * 255).astype("u1")
    found = []
    pos = lambda L: sorted({min(i, max(0, L - TILE)) for i in range(0, max(1, L - TILE + STEP), STEP)})
    for y in pos(n):
        for x in pos(w):
            t = img[y : y + TILE, x : x + TILE]
            if not area[int(y / z) : int((y + TILE) / z), int(x / z) : int((x + TILE) / z)].any():
                continue
            for m in _masks(t):
                s = m["segmentation"]
                r = np.where(s.any(1))[0]
                c = np.where(s.any(0))[0]
                A = m["area"]
                if not 0.04 * WANTED**2 < A < 4 * WANTED**2:
                    continue
                # a mask cut by the side of a tile (not of the picture) is left to the neighbouring tile
                if (
                    (r[0] == 0 and y > 0)
                    or (r[-1] == t.shape[0] - 1 and y + TILE < n)
                    or (c[0] == 0 and x > 0)
                    or (c[-1] == t.shape[1] - 1 and x + TILE < w)
                ):
                    continue
                found.append((A, m["stability_score"], y, x, s))
    lab = np.zeros((n, w), "i4")
    size = {}
    k = 0
    for A, q, y, x, s in sorted(found, key=lambda t: -t[0]):  # large first, small ones on top
        o = lab[y : y + s.shape[0], x : x + s.shape[1]]
        ids, cnt = np.unique(o[s], return_counts=True)
        if any(i and c > 0.6 * A and c > 0.6 * size[i] for i, c in zip(ids, cnt)):
            continue  # the same grain from two tiles
        k += 1
        size[k] = A
        o[s] = k
    left = np.bincount(lab.ravel(), minlength=k + 1)
    keep = np.array([0] + [i if left[i] > 0.4 * size[i] else 0 for i in range(1, k + 1)])
    lab = keep[lab]
    iy = ((np.arange(a.shape[0]) + 0.5) * n / a.shape[0]).astype(int)
    ix = ((np.arange(a.shape[1]) + 0.5) * w / a.shape[1]).astype(int)
    lab = np.where(area, lab[np.ix_(iy, ix)], 0)
    lab = np.unique(lab, return_inverse=True)[1].reshape(a.shape).astype("i4")
    f.parent.mkdir(exist_ok=True)
    np.savez_compressed(f, lab=lab)
    return lab, "SAM 2.1"
