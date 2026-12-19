"""Sparse-scene surfaces for our own scan lists: a few separate objects on a flat substrate.

    from copilot.official.sparse import SPARSE_KINDS, sparse_surface
    surface = sparse_surface("sparse_blobs", seed=7, pixel_size_nm=5.0)   # float32 nm, (1024, 1024)

    python -m copilot.official.sparse      # self-check; writes results/track_a/sparse_kinds.png

Why: the official scans built on SimuScan images (bacteria, dna, geometric, mixed) and on real DNA images are
scenes of about ten objects with different edge softness, so the sharpness a line shows follows the object under
it. The analytic kinds look alike from line to line; a detector fitted on them alone takes such clean scans for
tip damage (track A, 2026-12-15). These kinds imitate the look, they are not SimuScan:
  sparse_blobs    round blobs and rods, about 50 nm, soft to very soft edges   (SimuScan bacteria)
  sparse_shapes   flat polygons and ellipses, about 20 nm, crisp edges         (SimuScan geometric)
  sparse_strands  thin curved strands and loops, about 2 nm, faint triangles   (SimuScan dna, real DNA)
  sparse_mixed    all of them, about 20 nm                                     (SimuScan mixed)
Object sizes are in pixels, as in the SimuScan sets (the same scene scale at 1 and 5 nm/px).
"""
from __future__ import annotations

import copilot.official.scoring  # noqa: F401  first: puts the env DLL folder on the search path

import numpy as np
from scipy.ndimage import gaussian_filter

SPARSE_KINDS = ("sparse_blobs", "sparse_shapes", "sparse_strands", "sparse_mixed")
RELIEF_NM = {"sparse_blobs": 50.0, "sparse_shapes": 20.0, "sparse_strands": 2.0, "sparse_mixed": 20.0}
_OBJECTS = {"sparse_blobs": ("blob", "blob", "rod"), "sparse_shapes": ("polygon", "polygon", "ellipse"),
            "sparse_strands": ("strand", "strand", "strand", "faint"),
            "sparse_mixed": ("blob", "rod", "polygon", "ellipse", "strand", "strand", "faint")}


def _edge(d: np.ndarray, soft: float) -> np.ndarray:
    """Height profile 0..1 from the signed distance d (px, negative inside): smooth step of width `soft`."""
    t = np.clip(0.5 - d / soft, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _stamp(surface: np.ndarray, cx: float, cy: float, reach: float, height: float, soft: float, sdf) -> None:
    """Raise the surface to the object given by sdf(u, v) on the patch within `reach` px of its centre."""
    ny, nx = surface.shape
    reach += soft
    x0, x1 = max(0, int(cx - reach)), min(nx, int(cx + reach) + 1)
    y0, y1 = max(0, int(cy - reach)), min(ny, int(cy + reach) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    v, u = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    patch = surface[y0:y1, x0:x1]
    np.maximum(patch, height * _edge(sdf(u - cx, v - cy), soft), out=patch)


def _strand(surface: np.ndarray, rng: np.random.Generator, cx: float, cy: float, height: float) -> None:
    """A thin curved strand (open or closed loop) from a smooth random walk of the heading."""
    n = int(rng.integers(80, 400))
    if rng.random() < 0.4:  # closed loop: a wobbly circle
        a = np.linspace(0, 2 * np.pi, n)
        r = n / (2 * np.pi) * (1 + 0.25 * np.sin(rng.integers(2, 5) * a + rng.uniform(0, 6.3)))
        px, py = cx + r * np.cos(a), cy + r * np.sin(a)
    else:
        heading = rng.uniform(0, 2 * np.pi) + np.cumsum(gaussian_filter(rng.normal(0, 0.6, n), 4))
        px, py = cx + np.cumsum(np.cos(heading)), cy + np.cumsum(np.sin(heading))
    ny, nx = surface.shape
    keep = (px >= 0) & (px < nx) & (py >= 0) & (py < ny)
    if not keep.any():
        return
    mask = np.zeros_like(surface)
    mask[py[keep].astype(int), px[keep].astype(int)] = 1.0
    mask = gaussian_filter(mask, rng.uniform(1.0, 2.2))
    np.maximum(surface, height * mask / mask.max(), out=surface)


def sparse_surface(kind: str, *, seed: int, shape: tuple[int, int] = (1024, 1024),
                   pixel_size_nm: float = 1.0) -> np.ndarray:
    """float32 true_surface[ny, nx] in nm, substrate near zero. Same arguments, same scene.

    pixel_size_nm does not change the scene in pixels (see module docstring); it is accepted so the call
    matches the organisers' `generate_surface`.
    """
    if kind not in SPARSE_KINDS:
        raise ValueError(f"kind must be one of {SPARSE_KINDS}")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    ny, nx = shape
    surface = np.zeros(shape, np.float64)
    relief = RELIEF_NM[kind] * rng.uniform(0.7, 1.3)
    for _ in range(int(rng.integers(5, 15))):
        what = _OBJECTS[kind][rng.integers(len(_OBJECTS[kind]))]
        cx, cy = rng.uniform(0, nx), rng.uniform(0, ny)
        height = relief * rng.uniform(0.5, 1.0)  # SimuScan: height variation up to 50 %
        c, s = np.cos(a := rng.uniform(0, np.pi)), np.sin(a)
        if what == "blob":
            r = rng.uniform(35, 75)
            _stamp(surface, cx, cy, r, height, rng.uniform(4, 45), lambda u, v: np.hypot(u, v) - r)
        elif what == "rod":
            r, half = rng.uniform(18, 40), rng.uniform(60, 180)
            _stamp(surface, cx, cy, r + half, height, rng.uniform(2, 14),
                   lambda u, v: np.hypot(np.maximum(np.abs(u * c + v * s) - half, 0), -u * s + v * c) - r)
        elif what == "ellipse":
            ra, rb = rng.uniform(25, 50), rng.uniform(15, 35)
            _stamp(surface, cx, cy, max(ra, rb), height, rng.uniform(1, 4),
                   lambda u, v: (np.hypot((u * c + v * s) / ra, (-u * s + v * c) / rb) - 1) * min(ra, rb))
        elif what in ("polygon", "faint"):
            sides = 3 if what == "faint" else int(rng.choice((3, 4, 6)))
            r = rng.uniform(25, 50)
            k = a + 2 * np.pi * np.arange(sides) / sides
            if what == "faint":
                height *= 0.3
            _stamp(surface, cx, cy, r, height, rng.uniform(1, 4), lambda u, v: np.max(
                u[..., None] * np.cos(k) + v[..., None] * np.sin(k), axis=-1) - r * np.cos(np.pi / sides))
        else:
            _strand(surface, rng, cx, cy, height if kind == "sparse_strands" else relief * rng.uniform(0.1, 0.4))
    # substrate roughness, smooth over a few pixels
    surface += gaussian_filter(rng.normal(0, 1, shape), rng.uniform(1.5, 5)) * rng.uniform(0.02, 0.15) * 5
    # fine texture, pixel scale, different on the objects and on the substrate (version 2, 2026-12-15: the
    # official SimuScan scans show sharpness at 1 px that changes along the scan; ours had none). Drawn after
    # everything else, so the objects of a seed are the same as in version 1.
    texture = gaussian_filter(rng.normal(0, 1, shape), rng.uniform(0.4, 1.2))
    scale = min(1.0, relief / 20.0)
    amp_obj, amp_bg = rng.uniform(0, 1.2) * scale, rng.uniform(0, 0.4) * scale
    surface += texture / texture.std() * np.where(surface > 0.2 * surface.max(), amp_obj, amp_bg)
    if rng.random() < 0.5:  # ponytail: half the scenes get the 8-bit steps of a PNG source image
        step = surface.max() / 255.0
        surface = np.round(surface / step) * step
    return (surface - surface.min()).astype(np.float32)


if __name__ == "__main__":
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for j, kind in enumerate(SPARSE_KINDS):
        for i in range(2):
            z = sparse_surface(kind, seed=10 + i, pixel_size_nm=(1.0, 5.0)[i])
            assert z.shape == (1024, 1024) and z.dtype == np.float32 and z.min() == 0.0
            assert 0.3 * RELIEF_NM[kind] < z.max() < 1.8 * RELIEF_NM[kind], (kind, z.max())
            assert (z > 0.2 * z.max()).mean() < 0.5, "scene is not sparse"
            assert np.array_equal(z, sparse_surface(kind, seed=10 + i, pixel_size_nm=(1.0, 5.0)[i]))
            ax[i, j].imshow(z, cmap="afmhot")
            ax[i, j].set_title(f"{kind}, seed {10 + i}: {z.max():.1f} nm", fontsize=9)
    assert not np.array_equal(sparse_surface("sparse_blobs", seed=1), sparse_surface("sparse_blobs", seed=2))
    out = Path(__file__).resolve().parents[2] / "results" / "track_a" / "sparse_kinds.png"
    fig.tight_layout()
    fig.savefig(out, dpi=60)
    print(f"wrote {out}")
    print("all checks passed")
