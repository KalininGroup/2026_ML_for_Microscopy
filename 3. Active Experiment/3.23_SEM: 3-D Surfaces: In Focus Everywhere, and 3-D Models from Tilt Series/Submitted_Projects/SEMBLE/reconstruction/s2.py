"""S2: focus stack to all-in-focus image, per-pixel working distance and height map.

The maths is Petar's, called from his own file (reconstruction/s2_depth_from_focus.py, PR #13), not copied:
  1. focus_energy: difference of Gaussians (sigma, 2 sigma), squared, averaged over a window, per frame.
  2. peak_gauss: per pixel, the best frame, refined to a sub-frame height by a Gaussian (log-parabola) fit.
  3. Confidence = peak energy / the pixel's 10th percentile energy over the frames.
  4. smooth_edge: height map smoothed by a confidence-weighted, image-guided least-squares fit at 1/ds resolution.
When he changes that file, this function changes with it.

What this file adds (the contract of INTERFACES.md): the image and the reported working distance come from the real
frame nearest to the smoothed height. The scorer judges focus from the reported working distance, so a pixel must
really have been recorded there. Measured on S2-a seed 3 (harness): his smooth working distance map reported as is
puts 53% of pixels in focus, the nearest real frame 94%, with the same height map (RMS 739 nm either way).

His peak_gauss needs evenly spaced working distances (his stacks are). For an uneven stack (the adaptive stack) the
fractional peak is interpolated over the frame positions instead, with the same fit.

Needs numpy, scipy and OpenCV (his smoothing uses cv2.resize).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

from reconstruction import s2_depth_from_focus as petar

PARAMS = {
    "subframe": True,
    "median": 1,
    "window_px": 21,        # window of the focus energy (Petar's sweep: 21; his script default is 15)
    "dog_sigma_px": 1.0,    # band-pass: Gaussian(sigma) minus Gaussian(2 sigma)
    "smooth": True,         # edge-aware smoothing of the height map
    "lam": 30.0,            # smoothing strength (Petar's sweep: 30; his script default is 20)
    "sigma_i": 50.0,        # image edges (grey levels) that stop the smoothing
    "ds": 4,                # the smoothing is solved at 1/ds resolution
    "conf_pow": 1.0,        # weight = confidence ** conf_pow
    "conf_clip": 4.0,       # confidence, relative to its median, is clipped here
}


def _peak_index(E: np.ndarray):
    """Fractional frame index of the focus peak per pixel (Gaussian fit through 3 values), and the best frame."""
    n = E.shape[0]
    k = E.argmax(0)
    kc = np.clip(k, 1, n - 2) if n >= 3 else k
    if n < 3:
        return k.astype(np.float64), k
    a, b, c = (np.log(np.take_along_axis(E, (kc + d)[None], 0)[0] + 1e-6) for d in (-1, 0, 1))
    den = a - 2.0 * b + c
    ok = den < -1e-9
    off = np.where(ok, 0.5 * (a - c) / np.where(ok, den, 1.0), 0.0)
    return kc + np.clip(off, -1.0, 1.0), k                     # at the first or last frame: fit on the 3 nearest


def reconstruct(frames: list, meta: dict, params: dict | None = None) -> dict:
    p = {**PARAMS, **(params or {})}
    stack = np.asarray([np.asarray(f, np.float32) for f in frames])
    n = len(stack)
    wds = np.array([e["wd_mm"] for e in meta["frames"]], float)
    order = np.argsort(wds)                                  # ascending WD = descending height; any input order
    stack, wds = stack[order], wds[order]
    wd_ref = float(wds.max())

    E = petar.focus_energy(stack, float(p["dog_sigma_px"]), int(p["window_px"]))
    steps = np.diff(wds)
    if not p["subframe"]:
        k = E.argmax(0)
        height = (wd_ref - wds[k]) * 1e3
    elif n >= 3 and np.allclose(steps, steps[0], rtol=1e-3, atol=1e-9):          # his stacks: evenly spaced
        height, k = petar.peak_gauss(E, (wd_ref - wds) * 1e3)                  # um, descending with frame index
    else:
        pos, k = _peak_index(E)
        height = (wd_ref - np.interp(pos, np.arange(n), wds)) * 1e3
    if p["median"] > 1:
        height = median_filter(height, size=p["median"])
    conf = E.max(0) / (np.percentile(E, 10, axis=0) + 1e-6)
    if p["smooth"]:
        guide = gaussian_filter(np.take_along_axis(stack, k[None], 0)[0], 1.5)
        height = petar.smooth_edge(height, conf, guide, float(p["lam"]), float(p["sigma_i"]), int(p["ds"]),
                                   float(p["conf_pow"]), float(p["conf_clip"]))

    # the image and the reported WD: the real frame whose focus height is nearest to the height at that pixel
    frame_h = (wd_ref - wds) * 1e3
    src = np.abs(height[None] - frame_h[:, None, None]).argmin(0) if n <= 32 else \
        np.clip(np.rint(np.interp(height, frame_h[::-1], np.arange(n)[::-1])).astype(int), 0, n - 1)
    image = np.take_along_axis(stack, src[None], 0)[0]
    return {
        "image": np.clip(image, 0, 255).astype(np.uint8),
        "focus_wd_mm": wds[src].astype(np.float32),                      # a working distance really recorded
        "height_um": height.astype(np.float32),
    }
