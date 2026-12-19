"""Where one cryo-ET or placenta prediction is likely wrong: per-voxel checks for the 3D error maps (T035).

Each check gives a bool map, the same shape as the prediction, True where it flags the voxel. The error map is their
count (`count`), float32, 0 = confident, as `scripts/fibsem_errormaps.py` does in 2D: the checks are counted, not
weighted, since their own units differ. Nothing here reads the ground truth or the other predictions.

Cryo-ET, `CRYOET_CHECKS`. `m = (light - z) / (light - dark)` is the membrane value of a voxel (about 1 on the centre of
a typical wall, 0 in its surroundings). `dark` and `light` come from the tomogram's typical wall
(`cryoet_population.reference`), from the image only; without one (fewer than 10 strong rings), from the prediction's
own fitted rings, as `cryoet_wall.ring_features` does.
- `precision`: object-slices whose mean `m` is below `WALL_CUT`: the label is off the dark wall. Counted per
  object-slice, since a single voxel of the wall is too noisy (T006, T008);
- `completeness`: along each circle fitted to the label, the dark sectors of the wall band that are almost unlabelled;
- `oversized`: objects wider than `cryoet_objects.WIDE` (two vesicles drawn as one, or an odd shape);
- `fit_fail`: object-slices where no circle fits;
- `fragment`: components and holes under `SMALL` voxels (a vesicle lumen is a larger hole);
- `missed_ring`: strong dark rings of the image with no label (T027's `missed_ring_mass`, voxel by voxel).

Placenta, `PLACENTA_CHECKS`:
- `weak_edge`: boundary voxels where the local edge ratio (grey-level change on the boundary / the same `SHIFT` voxels
  away, smoothed along the boundary) is below 1, the value of a boundary with no link to the image
  (`placenta_image.edge_score`, locally);
- `fragment`: components and holes under `SMALL` voxels (larger holes are mostly blood spaces).

    prep = prepare("cryoet", image, candidates)    # once per volume; placenta: prepare("placenta", image)
    flags = maps("cryoet", prep, mask)             # {check: bool map}
    emap = count(flags)

The thresholds were written in tasks/T035-3d-errormaps.md before the first run.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from hack.features.cryoet_objects import MIN_PIXELS, object_table
from hack.features.cryoet_population import reference
from hack.features.cryoet_wall import (
    ANGLES,
    CUTOFF,
    HALF_WALL,
    OFFSETS,
    covered,
    normalise,
)
from hack.features.placenta_image import SHIFT, gradient
from hack.features.structure import fragment_map

CRYOET_CHECKS = ["precision", "completeness", "oversized", "fit_fail", "fragment", "missed_ring"]
PLACENTA_CHECKS = ["weak_edge", "fragment"]
CHECKS = {"cryoet": CRYOET_CHECKS, "placenta": PLACENTA_CHECKS}

SMALL = {"cryoet": 500, "placenta": 1000}  # fragment and hole size, voxels at full resolution (T009)
WALL_CUT = 0.5  # membrane value: halfway between the surroundings (0) and a typical wall centre (1)
SECTORS = 8  # completeness: sectors of the wall band around a fitted circle
SECTOR_LABELLED = 0.2  # a sector with less than this share labelled is unlabelled (as cryoet_wall.COVERED)
RING_BAND = 2  # missed_ring: radius +/- this, voxels
RING_SLICES = 2  # missed_ring: slices z +/- this
EDGE_SIGMA = (2, 8, 8)  # weak_edge: smoothing along the boundary, voxels (z, y, x)
EDGE_CUT = 1.0  # weak_edge: local ratio below this is no better than a boundary moved SHIFT voxels away


def count(flags: dict[str, np.ndarray]) -> np.ndarray:
    """The error map: how many checks flag each voxel, float32."""
    out = np.zeros(next(iter(flags.values())).shape, np.float32)
    for f in flags.values():
        out += f
    return out


def prepare(dataset: str, image: np.ndarray, candidates: pd.DataFrame | None = None) -> dict:
    """What every prediction of one volume shares. Cryo-ET needs the ring candidates of the image
    (`cryoet_wall.find_candidates`, or its cache)."""
    image = np.asarray(image, dtype=np.float32)
    if dataset == "cryoet":
        z = normalise(image)
        ref = reference(z, candidates)
        return {"z": z, "candidates": candidates, "levels": wall_levels(ref.profile_med) if ref.ok else None}
    if dataset == "placenta":
        grad = gradient(image)
        return {"grad": grad, "shifted": shifted_gradient(grad)}
    raise ValueError(f"unknown 3D dataset {dataset!r}")


def maps(dataset: str, prep: dict, mask: np.ndarray) -> dict[str, np.ndarray]:
    """{check: bool map} of one prediction."""
    mask = np.asarray(mask, dtype=bool)
    if dataset == "cryoet":
        return cryoet_maps(prep["z"], mask, prep["candidates"], prep["levels"])
    return placenta_maps(prep["grad"], prep["shifted"], mask)


# ---------- cryo-ET ----------

def wall_levels(profile: np.ndarray) -> tuple[float, float] | None:
    """(dark, light) of a wall profile across `cryoet_wall.OFFSETS`, as `ring_features` reads them. None when the
    profile shows no dark wall."""
    if profile is None or not np.isfinite(profile).all():
        return None
    dark = float(profile[9:12].mean())
    light = float((profile[2:5].mean() + profile[16:19].mean()) / 2)
    return (dark, light) if light > dark else None


def own_levels(z: np.ndarray, lab: np.ndarray, rings: pd.DataFrame) -> tuple[float, float] | None:
    """(dark, light) from the prediction's own fitted circles, as `cryoet_wall.ring_features` computes its profile."""
    on_label = []
    for i, k, cx, cy, r in rings[["object", "z", "cx", "cy", "r"]].itertuples(index=False):
        rr = r + OFFSETS[None]
        at = [cy + rr * np.sin(ANGLES)[:, None], cx + rr * np.cos(ANGLES)[:, None]]
        who = ndi.map_coordinates(lab[k], at, order=0)
        value = ndi.map_coordinates(z[k], at, order=1, cval=np.nan)
        value[(who > 0) & (who != i)] = np.nan
        on_label.append(value[(who[:, 6:15] == i).any(1)])
    if not on_label:
        return None
    values = np.concatenate(on_label)
    if not len(values):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an offset with no value: NaN, handled by wall_levels
        return wall_levels(np.nanmean(values, axis=0))


def _band(shape: tuple[int, int], cy: float, cx: float, r: float, half: float):
    """Box (y0, y1, x0, x1) around a circle, and in it: the ring band |d - r| <= half, and the angle of each pixel."""
    y0, y1 = max(int(cy - r - half - 1), 0), min(int(cy + r + half + 2), shape[0])
    x0, x1 = max(int(cx - r - half - 1), 0), min(int(cx + r + half + 2), shape[1])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    band = np.abs(np.hypot(yy - cy, xx - cx) - r) <= half
    return (y0, y1, x0, x1), band, np.arctan2(yy - cy, xx - cx)


def cryoet_maps(z: np.ndarray, mask: np.ndarray, candidates: pd.DataFrame,
                levels: tuple[float, float] | None) -> dict[str, np.ndarray]:
    """The six cryo-ET checks of one prediction. `levels` = (dark, light) of the tomogram's typical wall, or None."""
    lab, objs, slices = object_table(mask)
    n = int(lab.max())
    rings = slices[slices["fits"]]
    if levels is None:
        levels = own_levels(z, lab, rings)
    out = {c: np.zeros(mask.shape, bool) for c in CRYOET_CHECKS}

    # one key per object-slice: z * (n + 1) + object, 0 off the objects
    key = np.where(lab > 0, np.arange(mask.shape[0], dtype=np.int64)[:, None, None] * (n + 1) + lab, 0)
    on = key > 0
    n_keys = mask.shape[0] * (n + 1)

    if levels is not None:
        dark, light = levels
        m = ((light - z) / (light - dark)).astype(np.float32)
        sums = np.bincount(key[on], m[on], minlength=n_keys)
        pixels = np.bincount(key[on], minlength=n_keys)
        with np.errstate(invalid="ignore", divide="ignore"):
            bad = (pixels >= MIN_PIXELS) & (sums / pixels < WALL_CUT)
        out["precision"] = bad[key] & on

        for i, k, cx, cy, r in rings[["object", "z", "cx", "cy", "r"]].itertuples(index=False):
            (y0, y1, x0, x1), band, angle = _band(mask.shape[1:], cy, cx, r, HALF_WALL)
            sub_lab, sub_mask, sub_m = lab[k, y0:y1, x0:x1], mask[k, y0:y1, x0:x1], m[k, y0:y1, x0:x1]
            band &= (sub_lab == 0) | (sub_lab == i)  # leave out the walls of other objects
            sector = ((angle + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
            for s in range(SECTORS):
                v = band & (sector == s)
                if v.any() and sub_mask[v].mean() < SECTOR_LABELLED and sub_m[v].mean() >= WALL_CUT:
                    out["completeness"][k, y0:y1, x0:x1] |= v & ~sub_mask

    big = np.zeros(n + 1, bool)
    big[objs.loc[objs["oversized"], "object"].to_numpy()] = True
    out["oversized"] = big[lab]

    failed = np.zeros(n_keys, bool)
    f = slices[~slices["fits"]]
    failed[f["z"].to_numpy() * (n + 1) + f["object"].to_numpy()] = True
    out["fit_fail"] = failed[key] & on

    out["fragment"] = fragment_map(mask, SMALL["cryoet"], max_hole=SMALL["cryoet"]) > 0

    strong = candidates[candidates["strength"] >= CUTOFF]
    if len(strong):
        missed = strong[~covered(mask, strong)]
        for c in missed.itertuples():
            (y0, y1, x0, x1), band, _ = _band(mask.shape[1:], c.y, c.x, c.radius, RING_BAND)
            out["missed_ring"][max(c.z - RING_SLICES, 0):c.z + RING_SLICES + 1, y0:y1, x0:x1] |= band
    return out


# ---------- placenta ----------

def shifted_gradient(grad: np.ndarray) -> np.ndarray:
    """Mean of the gradient `SHIFT` voxels away in +/- y and +/- x: per voxel, the denominator of `edge_score`."""
    out = np.zeros_like(grad)
    for move in [(SHIFT, 0), (-SHIFT, 0), (0, SHIFT), (0, -SHIFT)]:
        out += np.roll(grad, move, axis=(1, 2))
    return out / 4


def boundary(mask: np.ndarray) -> np.ndarray:
    """In-plane boundary voxels, as `placenta_image.edge_score` finds them."""
    edge = np.zeros_like(mask)
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[:, :, 1:] |= mask[:, :, 1:] != mask[:, :, :-1]
    return edge


def placenta_maps(grad: np.ndarray, shifted: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """The two placenta checks of one prediction."""
    edge = boundary(mask)
    e = edge.astype(np.float32)
    num = ndi.gaussian_filter(e * grad, EDGE_SIGMA)
    den = ndi.gaussian_filter(e * shifted, EDGE_SIGMA)
    del e
    weak = edge & (num < EDGE_CUT * den)
    del num, den
    return {"weak_edge": weak, "fragment": fragment_map(mask, SMALL["placenta"], max_hole=SMALL["placenta"]) > 0}
