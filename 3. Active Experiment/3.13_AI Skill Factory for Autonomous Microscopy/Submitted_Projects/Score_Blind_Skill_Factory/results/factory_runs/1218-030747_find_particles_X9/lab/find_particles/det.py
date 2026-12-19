import math
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation, feature


def flat(d, px):
    """Return (r, valid, sig_pix): flat-fielded relative image (dark particles negative)."""
    sm0 = ndi.gaussian_filter(d, 2.0)
    ref = float(np.percentile(sm0, 90))
    valid = ndi.binary_erosion(sm0 > 0.5 * ref, iterations=3, border_value=1)
    w = valid.astype(float)
    sb = max(8.0, 250.0 / px)
    for _ in range(3):
        bg = ndi.gaussian_filter(d * w, sb) / np.maximum(ndi.gaussian_filter(w, sb), 1e-6)
        r = (d / np.maximum(bg, 1e-9) - 1.0) * valid
        sp = 1.4826 * np.median(np.abs(r[valid] - np.median(r[valid]))) + 1e-9
        dark = ndi.binary_dilation(ndi.gaussian_filter(r, max(0.8, 2.5 / px)) < -2.5 * sp / 1.0, iterations=3)
        w = (valid & ~dark).astype(float)
    return r, valid, sp


def blobs(d, px, k=3.2, s_nm=3.0):
    r, valid, sp = flat(d, px)
    s = max(0.8, s_nm / px)
    rs = ndi.gaussian_filter(r, s)
    sig = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid]))) + 1e-12
    z = rs / sig
    return r, rs, z, valid, sig


def detect(d, px, lo, hi, asp, k=3.2, half=True, return_all=False):
    n = d.shape[0]
    r, rs, z, valid, sig = blobs(d, px, k)
    dark = (z < -k) & valid
    dark = morphology.remove_small_objects(dark, max_size=3)
    lab = measure.label(dark, connectivity=2)
    out = []
    inval = ndi.binary_dilation(~valid, iterations=2)
    if half:
        # refine each blob at half of its peak depth (but not above the detection threshold)
        mins = ndi.minimum(z, lab, index=np.arange(1, lab.max() + 1))
        thr_map = np.zeros(lab.max() + 1)
        thr_map[1:] = np.minimum(-k, 0.5 * np.asarray(mins))
        zthr = thr_map[lab]
        dil = ndi.grey_dilation(lab, size=(7, 7))
        zthr2 = thr_map[dil]
        reg = (z < zthr2) & (dil > 0)
        reg = reg & valid
        lab2 = measure.label(reg, connectivity=2)
    else:
        lab2 = lab
    needles = asp[0] >= 2.0
    for p in measure.regionprops(lab2, intensity_image=z):
        r0, c0, r1, c1 = p.bbox
        if r0 <= 0 or c0 <= 0 or r1 >= n or c1 >= n:
            continue
        if inval[p.slice][p.image].any():
            continue
        A = p.area * px * px
        if p.area < 3:
            continue
        if p.axis_minor_length < 1e-6:
            el = 1.0
            Lm = 2 * math.sqrt(A / math.pi)
        else:
            el = p.axis_major_length / p.axis_minor_length
            Lm = p.axis_major_length / 1.1547 * px
        if needles:
            if el < 2.0:
                continue
            w_mean = A / max(Lm, 1e-6)
            deq = (1.5 * w_mean * w_mean * Lm) ** (1.0 / 3.0)
            ae = Lm / max(w_mean, 1e-6)
        else:
            if el > 2.0:
                continue
            deq = 1.05 * math.sqrt(4.0 * A / math.pi)
            ae = el
        if not return_all and (deq < lo or deq > hi):
            continue
        cy, cx = p.centroid
        out.append((cx, cy, deq, ae, float(p.min_intensity)))
    return out
