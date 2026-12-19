"""Helper functions for the registration tests."""

import json
from dataclasses import replace

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.config import load_config
from find_it_measure_it.imaging import band_pass, pearson
from find_it_measure_it.core import Channel, Transform
from find_it_measure_it.registration import resample


def A_rotation(degrees: float, dy_um: float, dx_um: float) -> np.ndarray:
    """Rotation around the origin, plus translation, in (y, x): the convention of registration.py."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, dy_um], [s, c, dx_um]])


def transformed_synthetic(base, dy_px, dx_px, rotation_deg, scale, noise, seed) -> Channel:
    """Moving channel on the base grid, with moving(p) = base(A·p) plus Gaussian noise with
    deviation noise × base deviation. A = [R(rotation_deg) · diag(scale) | (dy_px · dy, dx_px · dx)]
    maps µm from the moving to µm of the base; scale is a number or a pair (y, x). Produced directly
    from scipy, without the package's resample, so the test does not confirm the code by itself."""
    px = np.asarray(base.px_um)
    A = A_rotation(rotation_deg, dy_px * px[0], dx_px * px[1])
    A[:, :2] *= scale
    i, j = np.indices(base.data.shape)
    q = np.tensordot(A[:, :2], np.stack([i * px[0], j * px[1]]), 1) + A[:, 2, None, None]
    coords = q / px[:, None, None]
    v = ndi.map_coordinates(np.where(base.mask, base.data, 0.0), coords, order=1, cval=0.0)
    ok = ndi.map_coordinates(base.mask.astype(float), coords, order=1, cval=0.0) > 0.999
    v = v + noise * base.data[base.mask].std() * np.random.default_rng(seed).standard_normal(v.shape)
    return Channel("moving", np.where(ok, v, np.nan), ok, base.px_um, base.unit, {"synthetic": A.tolist()})


def scene_with(scene, moving):
    """Return a copy of the scene with the moving channel added."""
    return replace(scene, channels={**scene.channels, moving.name: moving})


def mixed_scene(scene, other):
    """Return the scene with the channels of the other sample added, each named with a _<sample> suffix."""
    extra = {f"{n}_{other.sample}": replace(c, name=f"{n}_{other.sample}") for n, c in other.channels.items()}
    return replace(scene, channels={**scene.channels, **extra})


def rms_error_um(A, moving) -> float:
    """RMS distance, in µm, between each valid pixel of the synthetic moving channel transformed by the
    given matrix A and by the true synthetic matrix stored in the channel metadata."""
    p = np.stack(np.nonzero(moving.mask), 1) * np.array(moving.px_um)
    carry = lambda B: p @ np.asarray(B)[:, :2].T + np.asarray(B)[:, 2]
    return float(np.sqrt(((carry(A) - carry(moving.origin["synthetic"])) ** 2).sum(1).mean()))


def mean_band_corr(scene, t, rigid: bool) -> float:
    """Band correlation at σ 4 to 12 px between the fixed and the moving channel placed by t, using the
    following recipe (which gave the 0.44 and 0.48 of the findings):
    - the same mask on both sides of the filter: without the pit (SE dark dilated 35 px, and AFM 80 nm below the
      median, dilated 40 px) and without the border (erosion 8 px);
    - evaluation on the odd blocks of a 5 × 5 checkerboard over the valid part of the rigid stage.
    rigid=True uses the rigid stage; otherwise, the affine always out of the fit: a pixel in an even block of the
    4 × 4 checkerboard of the registration receives the affine fitted on the odd blocks, and the rest receives the one
    fitted on the even blocks."""
    fixed, moving = scene.channels[t.fixed], scene.channels[t.moving]
    se = ndi.gaussian_filter(scene.channels["se"].data, 2)
    without_pit = fixed.mask & ~ndi.binary_dilation(se < np.percentile(se, 1.5), iterations=35)
    put = lambda A: resample(moving, Transform(t.fixed, t.moving, np.asarray(A), np.zeros((6, 6)), {}), fixed)

    def mask(a):
        ok = np.isfinite(a)
        return ok & without_pit & ~ndi.binary_dilation(np.where(ok, a, np.inf) < np.median(a[ok]) - 0.08, iterations=40)

    rig = put(t.diag["A_rigid"])
    valid = mask(rig)
    ys, xs = np.nonzero(valid)
    n, (y0, x0) = 5, (ys.min(), xs.min())
    hy, wx = (ys.max() - y0) // n, (xs.max() - x0) // n
    odd = np.zeros_like(valid)
    for i in range(n):
        for j in range(n):
            sy, sx = slice(y0 + i * hy, y0 + (i + 1) * hy), slice(x0 + j * wx, x0 + (j + 1) * wx)
            if (i + j) % 2 and valid[sy, sx].mean() >= 0.5:
                odd[sy, sx] = True
    if rigid:
        a = rig
    else:
        even_blocks = np.zeros_like(valid)
        for b in t.diag["blocks"]:
            if b["is_even"]:
                even_blocks[b["lines"][0] : b["lines"][1], b["columns"][0] : b["columns"][1]] = True
        a = np.where(even_blocks, put(t.diag["A_odd"]), put(t.diag["A_even"]))
    M = mask(a)
    h = np.where(fixed.mask, fixed.data, 0.0)
    return pearson(
        band_pass(h, M, 4, 12),
        band_pass(np.nan_to_num(a), M, 4, 12),
        ndi.binary_erosion(M, iterations=8) & odd,
    )


def distance_to_saved_landmark_um(t, data) -> float:
    """Distance, in µm on the SEM, between the saved landmark and the EDS point that the saved coordinates link to it,
    taken to the SEM by t. In metadata/cross_modal_registration.json (order x, y): the predicted EDS pixel in
    eds6_to_sem5.predicted_landmark_eds_pixel_xy and the SEM pixel of the same landmark (the inclusion) in
    afm_to_sem.anchor_sem_xy_pixels; the world point from eds6_to_sem5 falls on that same pixel."""
    reg = json.loads((data / "Brass/data/Brass/metadata/cross_modal_registration.json").read_text(encoding="utf-8"))
    eds_px = np.array([reg["eds6_to_sem5"]["predicted_landmark_eds_pixel_xy"][e] for e in ("y", "x")])
    without_px = np.array(reg["afm_to_sem"]["anchor_sem_xy_pixels"][::-1], dtype=float)
    px = {c.name: np.array(c.px_um) for c in load_config("brass").channels}
    on_sem = t.apply((eds_px * px[t.moving])[None])[0]
    return float(np.hypot(*(on_sem - without_px * px[t.fixed])))


def smooth_channel(shape, px_um, seed) -> Channel:
    """White noise with a Gaussian filter of 8 px."""
    a = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape), 8)
    return Channel("f", a, np.ones(shape, bool), (px_um, px_um), "a.u.", {})


def empty_channel(shape, px_um) -> Channel:
    """Only the grid: shape and px."""
    return Channel("grid", np.full(shape, np.nan), np.zeros(shape, bool), (px_um, px_um), "a.u.", {})
