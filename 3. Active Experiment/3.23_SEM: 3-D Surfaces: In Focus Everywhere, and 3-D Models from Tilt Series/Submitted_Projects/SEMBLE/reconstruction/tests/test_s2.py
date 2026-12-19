"""Synthetic focus stack: a textured, tilted plane, blurred by its distance from each frame's working distance."""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reconstruction import s2  # noqa: E402


def make_stack(n=9, step_um=1.0, size=(96, 128), seed=0):
    rng = np.random.default_rng(seed)
    tex = gaussian_filter(rng.normal(size=size), 0.8)
    tex = 127 + 60 * tex / tex.std()
    yy, xx = np.mgrid[0:size[0], 0:size[1]]
    h = 1.0 + 4.0 * xx / size[1]                         # um above the lowest frame, a ramp across the field
    frame_h = np.arange(n) * step_um                      # focus height of each frame, um
    frames = []
    for fh in frame_h:
        d = np.abs(h - fh)                                # defocus per pixel, um
        out = np.zeros(size)
        for sigma in np.unique(np.round(d * 0.7, 1)):     # blur grows with defocus
            m = np.round(d * 0.7, 1) == sigma
            out[m] = gaussian_filter(tex, sigma)[m] if sigma > 0 else tex[m]
        frames.append(np.clip(out, 0, 255).astype(np.uint8))
    wds = [(10.0 - fh * 1e-3) for fh in frame_h]          # mm, higher focus height = smaller WD
    meta = {"frames": [{"wd_mm": float(w)} for w in wds]}
    return frames, meta, h, frame_h


def test_height_finer_than_the_step():
    frames, meta, h, frame_h = make_stack()
    res = s2.reconstruct(frames, meta, {"window_px": 9, "smooth": False})
    est = res["height_um"].astype(float)
    err = (est - est.mean()) - (h - h.mean())             # height_um = (median WD - WD) in um: higher = larger
    assert np.sqrt(np.mean(err[:, 16:-16] ** 2)) < 0.35  # step is 1.0 um, the fit must beat it clearly


def test_reported_wd_is_a_recorded_frame():
    frames, meta, _, _ = make_stack()
    res = s2.reconstruct(frames, meta)
    recorded = {np.float32(e["wd_mm"]) for e in meta["frames"]}
    assert set(np.unique(res["focus_wd_mm"])) <= recorded
    assert res["image"].dtype == np.uint8 and res["image"].shape == frames[0].shape


def test_frame_order_does_not_matter():
    frames, meta, _, _ = make_stack()
    a = s2.reconstruct(frames, meta)
    idx = np.random.default_rng(1).permutation(len(frames))
    b = s2.reconstruct([frames[i] for i in idx], {"frames": [meta["frames"][i] for i in idx]})
    assert np.allclose(a["height_um"], b["height_um"], atol=1e-4)


def test_flat_stack_does_not_crash():
    frames = [np.full((40, 40), 100, np.uint8)] * 5
    meta = {"frames": [{"wd_mm": 10.0 - i * 1e-3} for i in range(5)]}
    res = s2.reconstruct(frames, meta)
    assert np.isfinite(res["height_um"]).all()


def test_smoothing_helps_where_there_is_no_texture():
    """A smooth plateau has no focus information of its own: smoothing must pull it towards the textured edges."""
    frames, meta, h, _ = make_stack(size=(128, 128))
    frames = [f.copy() for f in frames]
    for f in frames:
        f[40:100, 40:100] = 120                          # a flat patch in every frame
    raw = s2.reconstruct(frames, meta, {"window_px": 9, "smooth": False})["height_um"].astype(float)
    sm = s2.reconstruct(frames, meta, {"window_px": 9})["height_um"].astype(float)
    patch = (slice(50, 90), slice(50, 90))
    err = lambda x: np.sqrt(np.mean(((x - x.mean()) - (h - h.mean()))[patch] ** 2))
    assert err(sm) < err(raw)
