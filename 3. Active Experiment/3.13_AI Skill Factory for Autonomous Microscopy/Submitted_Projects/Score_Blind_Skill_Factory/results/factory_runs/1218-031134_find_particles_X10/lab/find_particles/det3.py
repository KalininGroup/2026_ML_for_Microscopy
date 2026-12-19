import math
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.segmentation import watershed
from skimage.morphology import h_maxima


def flat(a, sigma_px):
    a = np.asarray(a, float)
    bg = ndi.gaussian_filter(a, sigma_px, mode="nearest")
    c = a / np.maximum(bg, 1e-9) - 1.0
    s = 1.4826 * np.median(np.abs(c - np.median(c))) + 1e-12
    w = (ndi.gaussian_filter((c < -2.5 * s).astype(float), 3.0) < 0.02).astype(float)
    num = ndi.gaussian_filter(a * w, sigma_px, mode="nearest")
    den = ndi.gaussian_filter(w, sigma_px, mode="nearest")
    bg2 = np.where(den > 0.05, num / np.maximum(den, 1e-9), bg)
    return a / np.maximum(bg2, 1e-9) - 1.0


def detect(img, pix, lo_nm, k_sig=4.0, frac=0.5):
    """dark objects -> list of dicts: x, y (px), area (px), major, minor, edge (px)"""
    n0, n1 = img.shape
    c = flat(img, max(20.0, 600.0 / pix))
    s_px = float(np.clip(0.15 * lo_nm / pix, 0.7, 1.5))
    sm = ndi.gaussian_filter(c, s_px)
    sig = 1.4826 * np.median(np.abs(sm - np.median(sm))) + 1e-12
    seed = sm < -k_sig * sig
    lab0 = label(seed)
    if lab0.max() == 0:
        return [], sig
    # per-object half-depth threshold: grow the mask to the half-depth contour of each seed
    depth = ndi.maximum(-sm, lab0, index=np.arange(1, lab0.max() + 1))
    # region: pixels below frac*depth of the nearest seed, found by watershed on sm limited to a loose mask
    loose = sm < -2.0 * sig
    lab1 = watershed(sm, markers=lab0, mask=loose | seed)
    dmap = np.zeros(lab0.max() + 1)
    dmap[1:] = depth
    thr = frac * dmap[lab1]
    mask = (-sm > np.maximum(thr, 2.0 * sig)) & (lab1 > 0)
    lab = label(mask)
    out = []
    for r in regionprops(lab):
        if r.area < 4:
            continue
        r0, c0, r1, c1 = r.bbox
        edge = min(r0, c0, n0 - r1, n1 - c1)
        cy, cx = r.centroid
        out.append({"x": cx, "y": cy, "area": float(r.area), "major": float(r.major_axis_length),
                    "minor": float(r.minor_axis_length), "edge": float(edge),
                    "depth": float(-sm[lab == r.label].min() / sig)})
    return out, sig
