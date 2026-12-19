"""Ground-truth-free structural, boundary and spatial metrics. Work for 2D and 3D masks."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number

NAN = float("nan")


def boundary_of(mask):
    return mask & ~ndi.binary_erosion(mask, border_value=1)


def structural_metrics(mask, min_obj=8):
    nd = mask.ndim
    out = {"fg_fraction": float(mask.mean()), "n_objects": 0, "small_object_fraction": NAN,
           "size_cv": NAN, "hole_fraction": NAN, "roughness": NAN, "euler_per_object": NAN}
    lab, n = ndi.label(mask, ndi.generate_binary_structure(nd, 1))
    out["n_objects"] = int(n)
    if n == 0:
        return out
    sizes = np.bincount(lab.ravel())[1:].astype(float)
    out["small_object_fraction"] = float((sizes < min_obj).mean())
    out["size_cv"] = float(sizes.std() / sizes.mean())
    filled = ndi.binary_fill_holes(mask)
    out["hole_fraction"] = float((filled & ~mask).sum() / mask.sum())
    # Surface irregularity: boundary voxels relative to an equal-volume disc/ball (relative, not absolute).
    b = boundary_of(mask)
    bcnt = np.bincount(lab[b], minlength=n + 1)[1:].astype(float)
    exp = 2 * np.sqrt(np.pi * sizes) if nd == 2 else (36 * np.pi) ** (1 / 3) * sizes ** (2 / 3)
    ok = sizes >= min_obj
    if ok.any():
        out["roughness"] = float(bcnt[ok].sum() / exp[ok].sum())
    try:
        out["euler_per_object"] = float(euler_number(mask, connectivity=1) / n)
    except Exception:
        pass
    return out


def boundary_metrics(mask, grad, grad_sorted, shift=2):
    """Edge alignment: does the boundary sit on a local gradient maximum? Compared with the same
    boundary displaced by +/- `shift` voxels. Smooth is not the same as correct, so this uses the image."""
    out = {"edge_score": NAN, "grad_percentile": NAN, "boundary_density": NAN}
    b = boundary_of(mask)
    if not b.any():
        return out
    gb = float(grad[b].mean())
    others = []
    for m2 in (ndi.binary_dilation(mask, iterations=shift), ndi.binary_erosion(mask, iterations=shift)):
        b2 = boundary_of(m2)
        if b2.any():
            others.append(float(grad[b2].mean()))
    if others:
        o = max(others)
        out["edge_score"] = (gb - o) / (gb + o + 1e-8)
    out["grad_percentile"] = float(np.searchsorted(grad_sorted, grad[b]).mean() / len(grad_sorted))
    out["boundary_density"] = float(b.mean())
    return out


def block_mean(arr, p):
    """Mean over non-overlapping p-sized blocks (crops the remainder)."""
    nd = arr.ndim
    sl = tuple(slice(0, (s // p) * p) for s in arr.shape)
    a = arr[sl].astype(np.float32)
    shp = []
    for s in a.shape:
        shp += [s // p, p]
    return a.reshape(shp).mean(axis=tuple(range(1, 2 * nd, 2)))


def label_speckle(mask):
    """Fraction of foreground-sized label noise: voxels that disagree with their 3-neighbourhood majority."""
    smooth = ndi.uniform_filter(mask.astype(np.float32), 3) > 0.5
    return float((smooth != mask).sum() / max(int(mask.sum()), 1))


def spatial_metrics(mask, patch):
    p = max(4, min(patch, min(mask.shape) // 2))
    bm = block_mean(mask, p)
    return {"label_speckle": label_speckle(mask),
            "patch_fg_cv": float(bm.std() / (bm.mean() + 1e-8))}
