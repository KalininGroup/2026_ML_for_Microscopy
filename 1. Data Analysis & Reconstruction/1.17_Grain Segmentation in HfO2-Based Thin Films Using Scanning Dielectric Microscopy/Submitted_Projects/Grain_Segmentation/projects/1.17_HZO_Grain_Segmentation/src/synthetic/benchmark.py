"""Synthetic Voronoi benchmark generator (Phase 4), driven by configs/label_free/synthetic_benchmark.yaml.

Everything here is SYNTHETIC. It tests algorithms against assumptions we chose; it says nothing about real HZO grains.
Per (seed, diameter) the cell structure (labels, height) is fixed; per difficulty level the degradation (blur, noise, lag) is added,
so low/mid/high renderings of one seed share the same ground truth.
Convention: arrays are float32 nm, shape (256, 256); x = axis 1 = fast scan axis.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt, gaussian_filter, shift as nd_shift
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "label_free" / "synthetic_benchmark.yaml"
SPLITS = ROOT / "configs" / "label_free" / "evaluation_splits.yaml"
LEVELS = ("low", "mid", "high")


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def block_seeds(name: str, splits: dict | None = None) -> list[int]:
    s = (splits or yaml.safe_load(SPLITS.read_text()))["synthetic_seeds"]
    key = {"development": "development", "held_out": "held_out", "robustness": "robustness", "scale": "scale_blocks"}[name]
    return list(range(s[key]["start"], s[key]["start"] + s[key]["count"]))


def voronoi_labels(rng: np.random.Generator, size: int, d_px: float) -> np.ndarray:
    """Jittered-grid seeds, one Lloyd step, nearest-seed labels. N = size^2 / (pi (d/2)^2)."""
    n_target = size * size / (np.pi * (d_px / 2) ** 2)
    g = max(2, int(round(np.sqrt(n_target))))
    cell = size / g
    gy, gx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    pts = np.stack([(gy.ravel() + rng.random(g * g)) * cell, (gx.ravel() + rng.random(g * g)) * cell], 1)
    yy, xx = np.mgrid[0:size, 0:size]
    grid = np.stack([yy.ravel() + 0.5, xx.ravel() + 0.5], 1)
    lab = cKDTree(pts).query(grid)[1]
    cnt = np.bincount(lab, minlength=len(pts)).astype(float)
    cy = np.bincount(lab, weights=grid[:, 0], minlength=len(pts)) / np.maximum(cnt, 1)
    cx = np.bincount(lab, weights=grid[:, 1], minlength=len(pts)) / np.maximum(cnt, 1)
    pts = np.where(cnt[:, None] > 0, np.stack([cy, cx], 1), pts)           # Lloyd step
    lab = cKDTree(pts).query(grid)[1]
    _, lab = np.unique(lab, return_inverse=True)                            # contiguous 0..K-1
    return (lab.reshape(size, size) + 1).astype(np.int32), pts


def height_map(rng, labels, pts_by_label, cfg):
    h = cfg["height_model"]
    k = labels.max()
    offs = rng.normal(0, h["cell_offset_std_nm"], k + 1)
    tilt = rng.normal(0, h["cell_tilt_std_nm_per_px"], (k + 1, 2))
    yy, xx = np.mgrid[0:labels.shape[0], 0:labels.shape[1]].astype(float)
    cy = np.bincount(labels.ravel(), weights=yy.ravel(), minlength=k + 1) / np.maximum(np.bincount(labels.ravel(), minlength=k + 1), 1)
    cx = np.bincount(labels.ravel(), weights=xx.ravel(), minlength=k + 1) / np.maximum(np.bincount(labels.ravel(), minlength=k + 1), 1)
    z = offs[labels] + tilt[labels, 0] * (yy - cy[labels]) + tilt[labels, 1] * (xx - cx[labels])
    bnd = find_boundaries(labels, mode="inner")
    d = distance_transform_edt(~bnd)
    z = z - h["groove_depth_nm"] * np.exp(-0.5 * (d / (h["groove_width_px"] / 2)) ** 2)
    return z


def correlated_noise(rng, shape, sigma_nm, sx=1.06, sy=0.39):
    w = gaussian_filter(rng.standard_normal(shape), (sy, sx))   # axes: (y, x); x is the fast axis
    return w / w.std() * sigma_nm


def level_params(cfg: dict, level: str) -> dict:
    d = cfg["degradation"]
    return {"blur_sigma_px": d["blur_sigma_px"][level], "noise_sigma_nm": d["noise"]["sigma_nm"][level]}


def generate(seed: int, diameter_nm: float = 32.0, level: str = "mid", *, robustness: bool = False, stress_streak=False,
             shared_noise: float | None = None, cfg: dict | None = None) -> dict:
    """Return dict with labels, height, reference (blurred, zero lag), forward, backward, boundary, params."""
    cfg = cfg or load_config()
    size = cfg["image"]["size_px"]
    nm_px = cfg["image"]["nm_per_pixel"]
    d_px = diameter_nm / nm_px
    ss = np.random.SeedSequence([int(seed), int(round(diameter_nm))])
    struct_rng = np.random.default_rng(ss.spawn(1)[0])
    labels, pts = voronoi_labels(struct_rng, size, d_px)
    height = height_map(struct_rng, labels, None, cfg)
    lvl_i = LEVELS.index(level)
    drng = np.random.default_rng(np.random.SeedSequence([int(seed), int(round(diameter_nm)), 17, lvl_i, int(robustness)]))
    p = level_params(cfg, level)
    if robustness:                                  # blur outside the development range; noise at the mid level
        lo, hi = cfg["degradation"]["robustness_blur_sigma_px"]
        p = {"blur_sigma_px": float(drng.uniform(lo, hi)), "noise_sigma_nm": cfg["degradation"]["noise"]["sigma_nm"]["mid"]}
    c_lo, c_hi = cfg["degradation"]["lag"]["c_px_range"]
    c = float(drng.uniform(c_lo, c_hi))
    sh = cfg["degradation"]["shared_noise_fraction"]["default"] if shared_noise is None else float(shared_noise)
    streak = cfg["degradation"]["row_offset_streak_sigma_nm"]["stress"] if stress_streak else cfg["degradation"]["row_offset_streak_sigma_nm"][level]
    ref = gaussian_filter(height, p["blur_sigma_px"])
    out = {}
    common = correlated_noise(drng, ref.shape, p["noise_sigma_nm"])
    for name, sgn in (("forward", +0.5), ("backward", -0.5)):
        m = nd_shift(ref, (0, -sgn * c), order=3, mode="nearest")   # m(x + sgn*c): shift array by -sgn*c along x
        indep = correlated_noise(drng, ref.shape, p["noise_sigma_nm"])
        n = np.sqrt(sh) * common + np.sqrt(1 - sh) * indep
        rows = drng.normal(0, streak, (ref.shape[0], 1)) if streak > 0 else 0.0
        out[name] = (m + n + rows).astype(np.float32)
    boundary = find_boundaries(labels, mode="outer")
    params = dict(seed=int(seed), diameter_nm=float(diameter_nm), level=level, robustness=bool(robustness), lag_c_px=c,
                  shared_noise_fraction=sh, streak_sigma_nm=float(streak), n_cells=int(labels.max()), **p)
    return dict(labels=labels, height=height.astype(np.float32), reference=ref.astype(np.float32), boundary=boundary,
                params=params, **out)


def array_digest(d: dict) -> str:
    h = hashlib.sha256()
    for k in ("labels", "height", "reference", "forward", "backward"):
        h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


def write_block(out_dir: Path, name: str, specs: list[dict]) -> list[dict]:
    """Write npz per sample into a NEW directory; return manifest entries. Refuses to overwrite."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    entries = []
    for s in specs:
        d = generate(**s)
        fn = f"seed{d['params']['seed']:04d}_d{int(d['params']['diameter_nm'])}nm_{d['params']['level']}{'_rob' if d['params']['robustness'] else ''}.npz"
        np.savez_compressed(out_dir / fn, labels=d["labels"], height=d["height"], reference=d["reference"],
                            forward=d["forward"], backward=d["backward"], boundary=d["boundary"])
        entries.append(dict(file=fn, block=name, array_sha256=array_digest(d), **d["params"]))
    (out_dir / "manifest.json").write_text(json.dumps(dict(block=name, config=str(CONFIG.name), entries=entries), indent=1))
    return entries
