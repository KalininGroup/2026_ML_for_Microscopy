"""Synthetic results, so the web app can be built before the real reconstruction exists.

Everything made here is labelled "mock" in the job status. Nothing in it comes from a microscope.
"""
from __future__ import annotations

import numpy as np

from .maps import height_rgb
from .ply import decimate_to, write_ply


def _rng(seed: int):
    return np.random.default_rng(seed)


def height_map(w=2048, h=1536, seed=3, balls=70):
    """Tin-ball-like height map in um: random domes of different sizes on a flat base."""
    rng = _rng(seed)
    hm = np.zeros((h, w), dtype=np.float32)
    for _ in range(balls):
        r = float(rng.uniform(25, 160))
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        x0, x1 = int(max(cx - r, 0)), int(min(cx + r + 1, w))
        y0, y1 = int(max(cy - r, 0)), int(min(cy + r + 1, h))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        dome = np.sqrt(np.clip(r * r - d2, 0, None)) * (r / 100.0) * 0.06  # um
        np.maximum(hm[y0:y1, x0:x1], dome.astype(np.float32), out=hm[y0:y1, x0:x1])
    return hm


def all_in_focus(hm, seed=3):
    """Shaded grey image from a height map, with some noise (uint8)."""
    rng = _rng(seed + 1)
    gy, gx = np.gradient(hm)
    shade = 0.55 - 6.0 * (gx * 0.7 + gy * 0.7)
    img = shade + 0.25 * (hm / max(float(hm.max()), 1e-6)) + rng.normal(0, 0.04, hm.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def uv_sphere(centre, radius, n):
    """Triangle mesh of a sphere with n segments. Returns (V, F)."""
    u = np.linspace(0, np.pi, n + 1)
    v = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    V = np.column_stack([
        centre[0] + radius * np.sin(uu).ravel() * np.cos(vv).ravel(),
        centre[1] + radius * np.sin(uu).ravel() * np.sin(vv).ravel(),
        centre[2] + radius * np.cos(uu).ravel(),
    ]).astype(np.float32)
    cols = 2 * n
    idx = np.arange((n + 1) * cols).reshape(n + 1, cols)
    a, b = idx[:-1, :], idx[:-1, np.r_[1:cols, 0]]
    c, d = idx[1:, :], idx[1:, np.r_[1:cols, 0]]
    F = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    return V, F.astype(np.uint32)


def sphere_pile(seed=3, count=40, n=64, region_um=3.0):
    """A pile of spheres on a plane, in um, centred on the region. About 20 000 faces per sphere at n=64."""
    rng = _rng(seed)
    Vs, Fs, off = [], [], 0
    for _ in range(count):
        r = float(rng.uniform(0.08, 0.2))
        c = (rng.uniform(-region_um / 2, region_um / 2), rng.uniform(-region_um / 2, region_um / 2), r)
        V, F = uv_sphere(c, r, n)
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    g = region_um / 2
    ground = np.array([[-g, -g, 0], [g, -g, 0], [g, g, 0], [-g, g, 0]], dtype=np.float32)
    Vs.append(ground)
    Fs.append(np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32) + off)
    return np.concatenate(Vs), np.concatenate(Fs)


def write_s2(out_dir, size=(2048, 1536), seed=3):
    from PIL import Image
    w, h = size
    hm = height_map(w, h, seed)
    img = all_in_focus(hm, seed)
    Image.fromarray(img).save(out_dir / "all_in_focus.png", compress_level=1)
    Image.fromarray(height_rgb(hm)).save(out_dir / "height_preview.png", compress_level=1)
    np.save(out_dir / "height_um.npy", hm)
    np.save(out_dir / "focus_wd_mm.npy", (5.0 - hm * 1e-3).astype(np.float32))
    return ["all_in_focus.png", "height_preview.png", "height_um.npy", "focus_wd_mm.npy"]


def write_s3(out_dir, seed=3, lod_faces=150_000):
    V, F = sphere_pile(seed)
    write_ply(out_dir / "model.ply", V, F)
    V2, F2 = decimate_to(V, F, lod_faces)
    write_ply(out_dir / "model_lod.ply", V2, F2)
    return ["model.ply", "model_lod.ply"]
