"""Planted-truth generator.

The ground truth is written down FIRST as an explicit 3x3 matrix, and the
synthetic "other modality" image is then produced from it with
scipy.ndimage.affine_transform, which is not part of the registration engine.
Nothing here calls micro_reg, so no fixture is authored by the code under test.

Error is measured as the root-mean-square distance, in fixed-image pixels,
between the four corners of the moving image mapped by the true matrix and by
the recovered matrix.  That is convention-free: it cannot be fudged by an axis
or sign disagreement, and it tests the closed-form affine as well as the search.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def truth_affine(mirror, theta_deg, scale, shift, moving_shape):
    """Known transform, moving (row,col,1) -> fixed (row,col,1).

    Built here by construction; the engine has its own independent closed form.
    """
    Hm, Wm = moving_shape
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    A = np.eye(3)
    if mirror:
        A = np.array([[1.0, 0, 0], [0, -1.0, Wm - 1.0], [0, 0, 1.0]])
    T1 = np.array([[1, 0, -(Hm - 1) / 2.0], [0, 1, -(Wm - 1) / 2.0], [0, 0, 1]])
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    Z = np.diag([scale, scale, 1.0])
    T3 = np.array([[1, 0, float(shift[0])], [0, 1, float(shift[1])], [0, 0, 1]])
    return T3 @ Z @ R @ T1 @ A


def corner_rmse(A_true, A_hat, moving_shape):
    """RMS distance (fixed px) between the two mappings of the moving corners."""
    Hm, Wm = moving_shape
    pts = np.array([[0, 0, 1], [0, Wm - 1, 1], [Hm - 1, 0, 1], [Hm - 1, Wm - 1, 1]],
                   float).T
    a = (A_true @ pts)[:2]
    b = (A_hat @ pts)[:2]
    return float(np.sqrt(((a - b) ** 2).sum(0).mean()))


def decompose(A):
    """Recover (mirror, theta_deg, scale) from a similarity matrix."""
    L = A[:2, :2]
    det = np.linalg.det(L)
    mirror = det < 0
    scale = float(np.sqrt(abs(det)))
    if mirror:
        L = L @ np.array([[1.0, 0.0], [0.0, -1.0]])
    # arctan2(L[1,0], L[0,0]): matches the engine's rotation block
    # R = [[c,-s],[s,c]]. Using L[0,1] instead returns -theta, which is the
    # convention the planted-truth generator happens to use; mixing the two cost
    # a debugging round, so both sides are decomposed with THIS function.
    theta = float(np.rad2deg(np.arctan2(L[1, 0], L[0, 0])))
    return bool(mirror), theta, scale


def contrast_remap(img, kind="nonmonotonic", rng=None):
    """Destroy the intensity relationship while keeping the structure.

    'nonmonotonic' is the hard case: a sine of the normalised intensity, so the
    Pearson correlation between the two modalities is near zero by construction
    and any intensity-correlation method must fail.
    """
    rng = rng or np.random.default_rng(0)
    lo, hi = np.percentile(img, [1, 99])
    x = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    if kind == "nonmonotonic":
        return np.sin(2.3 * np.pi * x + 0.4).astype(np.float32)
    if kind == "invert":
        return (1.0 - x).astype(np.float32)
    if kind == "gamma":
        return (x ** 2.5).astype(np.float32)
    return x.astype(np.float32)


def degrade(img, rng, snr=4.0, blur=1.5, n_blobs=12, stripe_amp=0.25):
    """Blur, vertical stripe artefact, dark contamination blobs, Gaussian noise.

    These mimic the three things that actually break registration on these data:
    the resolution gap, the montage stripe pattern in the TEM search maps, and
    the ice contamination blobs that appear in one modality only.
    """
    out = ndi.gaussian_filter(img.astype(np.float32), blur)
    h, w = out.shape
    sd = out.std() + 1e-6
    cols = np.sin(np.arange(w) * 2 * np.pi / max(rng.integers(18, 60), 1))
    out = out + stripe_amp * sd * cols[None, :]
    for _ in range(n_blobs):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        r = rng.integers(3, 12)
        y, x = np.ogrid[:h, :w]
        out = np.where((y - cy) ** 2 + (x - cx) ** 2 <= r * r,
                       out.min() - 0.3 * sd, out)
    out = out + (sd / max(snr, 1e-3)) * rng.standard_normal(out.shape)
    return out.astype(np.float32)


def make_plant(fixed, rng, mirror=None, theta=None, scale=None,
               moving_shape=(110, 110), snr=4.0, partial=None,
               remap="nonmonotonic", scramble=False, pure_noise=False,
               n_blobs=12, stripe_amp=0.25, select_structure=True, n_tries=24):
    """Return (moving, moving_mask, A_true, params).

    `partial` in (0,1] is the fraction of the moving image that is kept valid,
    simulating a field of view that only partly overlaps the large image.
    """
    Hf, Wf = fixed.shape
    Hm, Wm = moving_shape
    mirror = bool(rng.integers(0, 2)) if mirror is None else bool(mirror)
    theta = float(rng.uniform(-180, 180)) if theta is None else float(theta)
    scale = float(np.exp(rng.uniform(np.log(0.7), np.log(1.5)))) if scale is None \
        else float(scale)

    # Choose a translation that keeps the moving footprint inside the fixed image.
    # The crop is also required to contain structure: the cryoSXT mosaic is mostly
    # flat vacuum and support film, and a crop taken from a flat patch carries no
    # information to register with. Selection rule (added after the first pilot,
    # see LOG): among n_tries random placements keep the one whose band-passed
    # standard deviation is highest. Featureless crops are tested separately as
    # plant class P4, where the reliability score is required to FAIL.
    rad = 0.5 * scale * np.hypot(Hm, Wm)
    fb = ndi.gaussian_filter(fixed, 1.5) - ndi.gaussian_filter(fixed, 25.0)
    cands = []
    for _ in range(n_tries if select_structure else 1):
        cy = rng.uniform(rad, Hf - rad) if Hf - 2 * rad > 1 else Hf / 2
        cx = rng.uniform(rad, Wf - rad) if Wf - 2 * rad > 1 else Wf / 2
        y0, x0 = int(max(0, cy - rad)), int(max(0, cx - rad))
        y1, x1 = int(min(Hf, cy + rad)), int(min(Wf, cx + rad))
        cands.append((float(fb[y0:y1, x0:x1].std()), cy, cx))
    if select_structure:
        cands.sort(key=lambda t: -t[0])
    crop_bp_std, cy, cx = cands[0]
    # shift so that the moving centre lands on (cy,cx)
    A0 = truth_affine(mirror, theta, scale, (0.0, 0.0), moving_shape)
    ctr = A0 @ np.array([(Hm - 1) / 2.0, (Wm - 1) / 2.0, 1.0])
    shift = (cy - ctr[0], cx - ctr[1])
    A_true = truth_affine(mirror, theta, scale, shift, moving_shape)

    sampled = ndi.affine_transform(
        fixed, A_true[:2, :2], offset=A_true[:2, 2], output_shape=moving_shape,
        order=1, mode="constant", cval=np.nan,
    )
    valid = np.isfinite(sampled)
    sampled = np.where(valid, sampled, np.nanmedian(sampled[valid]) if valid.any() else 0)

    if pure_noise:
        moving = rng.standard_normal(moving_shape).astype(np.float32)
    elif scramble:
        b = 16
        blocks = [sampled[i:i + b, j:j + b]
                  for i in range(0, Hm - b + 1, b) for j in range(0, Wm - b + 1, b)]
        order = rng.permutation(len(blocks))
        moving = sampled.copy()
        k = 0
        for i in range(0, Hm - b + 1, b):
            for j in range(0, Wm - b + 1, b):
                moving[i:i + b, j:j + b] = blocks[order[k]]
                k += 1
        moving = degrade(contrast_remap(moving, remap, rng), rng, snr=snr,
                         n_blobs=n_blobs, stripe_amp=stripe_amp)
    else:
        moving = degrade(contrast_remap(sampled, remap, rng), rng, snr=snr,
                         n_blobs=n_blobs, stripe_amp=stripe_amp)

    mask = valid.copy()
    if partial is not None and partial < 1.0:
        keep = np.zeros(moving_shape, bool)
        nk = int(round(partial * Hm))
        if rng.integers(0, 2):
            keep[:nk] = True
        else:
            keep[Hm - nk:] = True
        mask &= keep
    mask = ndi.binary_erosion(mask, np.ones((5, 5)), border_value=0)
    params = dict(mirror=mirror, theta_deg=theta, scale=scale,
                  shift=[float(shift[0]), float(shift[1])], snr=snr,
                  partial=partial, remap=remap,
                  crop_bp_std=round(float(crop_bp_std), 4))
    return moving.astype(np.float32), mask, A_true, params
