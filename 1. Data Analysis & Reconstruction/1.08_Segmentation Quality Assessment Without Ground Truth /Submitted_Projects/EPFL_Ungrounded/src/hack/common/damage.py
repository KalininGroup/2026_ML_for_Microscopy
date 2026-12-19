"""Changes to a label or an image, for the training copies of the combiner (T015) and the damage tests.

One interface for every dataset:
- `damage(label, kind, level, rng, pixel_nm=None)`: a damaged copy of a label. 3D bool masks (cryo-ET, placenta)
  or 2D FIB-SEM labels (uint8, classes 0-4, which need `pixel_nm`: their levels are in nm).
- `misregister(label, kind, level, rng, pixel_nm=None)`: the label moved against the image, `shift` or `rotate`,
  in-plane, its shape kept.
- `vary_image(image, kind, level, rng)`: the image changed in a way that is not an error of the label (noise, blur,
  gamma, slow intensity drift). In 3D every change is in-plane or smooth, as the data are.

`KINDS[dataset]` lists, for each copy kind, every damage with its (mild, strong) level. `draw(kinds, rng)` picks one,
mild three times out of four: real model errors are mostly mild.

`EXAM_KINDS[dataset]` lists the exam damages (T031), in the same (mild, strong) form. They are never used in training:
only `scripts/make_copies.py --exam` makes them, to test whether a combiner learned quality or learned our damages.
The list was written before any fit and is not changed after seeing a result. No name is shared with `KINDS`.
- `class_dropped` (3D): every label in a box over all z, centred in-plane on a labelled voxel and covering `level`
  of the in-plane area, is removed: a whole region missed;
- `class_dropped_gis`, `class_dropped_vacuum` (FIB-SEM): the whole class merged into its neighbour (GIS to lamella,
  vacuum windows to background). There is no crack variant: all cracks to lamella is `cracks_deleted` at 1.0;
- `boundary_jitter`: every boundary moved by a short-range random in-plane displacement of typical size `level`
  (voxels, or nm for FIB-SEM): a rough, noisy boundary. In 3D the voxel count is kept exactly;
- `filled_ring` (cryo-ET): a share `level` of the vesicles drawn as solid disks (holes filled slice by slice).

The FIB-SEM damages themselves live in `hack.features.fibsem_damage`; this file only maps names and levels onto them.
A damage that cannot be placed (for example no crack to delete) returns the label unchanged: compare with the input.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

PATCH, SPECK = 12, 2  # smoothing of the random noise, in voxels: size of the patches and of the specks
CROSS = ndi.generate_binary_structure(2, 1)[None]  # in-plane only: placenta slices are used 8 voxels apart
MILD_SHARE = 0.75
VESICLE_MIN = 500  # voxels, as hack.features.cryoet_wall.MIN_SIZE: smaller cryo-ET objects are fragments
MERGE_REACH = 58  # voxels between centres: 2 x the 29-voxel vesicle width, so a gap of one vesicle at most

# FIB-SEM classes (hack.features.fibsem): 0 background, 1 GIS, 2 lamella, 3 crack, 4 vacuum.
_BG, _GIS, _LAM, _CRACK, _VAC = range(5)

_3D_COMMON = {"miss": (0.05, 0.15), "add": (0.05, 0.15), "erode": (2, 6), "dilate": (2, 6), "speckle": (0.02, 0.08)}
KINDS: dict[str, dict[str, dict[str, tuple]]] = {
    "placenta": {
        "label_damage": _3D_COMMON,
        "misregistration": {"shift": (4, 12), "rotate": (1.0, 3.0)},  # voxels, degrees
        "image_nuisance": {"noise": (0.1, 0.3), "blur": (0.7, 1.5), "gamma": (0.85, 0.6), "drift": (0.2, 0.5)},
    },
    "cryoet": {
        # vesicle walls are 3-5 voxels thick and the label covers about 1 % of the volume, so the sizes are smaller
        "label_damage": {"miss": (0.05, 0.15), "add": (0.002, 0.01), "erode": (1, 2), "dilate": (1, 2),
                         "speckle": (0.001, 0.005), "remove_vesicle": (0.1, 0.3), "merge_vesicles": (1, 4)},
        "misregistration": {"shift": (2, 5), "rotate": (1.0, 3.0)},
        "image_nuisance": {"noise": (0.1, 0.3), "blur": (0.7, 1.5), "gamma": (0.85, 0.6), "drift": (0.2, 0.5)},
    },
    "fibsem": {
        "label_damage": {
            "crack_in_vacuum": (100, 400), "crack_in_bulk": (100, 400),  # blob radius, nm
            "vacuum_in_bulk": (100, 400), "bg_in_lamella": (100, 400),
            "speckle": (5, 40),  # number of 100 nm squares
            "lamella_eats_gis": (50, 200), "gis_over_lamella": (50, 200),  # boundary moved, nm
            "vacuum_eats_lamella": (50, 200), "lamella_into_vacuum": (50, 200),
            "cracks_deleted": (0.5, 1.0), "crack_as_vacuum": (0.3, 1.0),  # share of crack pieces
        },
        "misregistration": {"shift": (50, 200), "rotate": (0.5, 2.0)},  # nm, degrees
        "image_nuisance": {"noise": (0.1, 0.3), "blur": (0.7, 1.5), "gamma": (0.85, 0.6), "drift": (0.2, 0.5)},
    },
}

# Exam damages (T031): never in training. Written 2026-12-17, before any fit; not to be changed after a result.
EXAM_KINDS: dict[str, dict[str, tuple]] = {
    "placenta": {"class_dropped": (0.10, 0.25), "boundary_jitter": (2, 4)},  # share of the in-plane area; voxels
    "cryoet": {"class_dropped": (0.10, 0.25), "boundary_jitter": (1, 2), "filled_ring": (0.3, 1.0)},
    "fibsem": {"class_dropped_gis": (1.0, 1.0), "class_dropped_vacuum": (1.0, 1.0),  # the whole class, no level
               "boundary_jitter": (30, 80)},  # nm
}
JITTER_SIGMA = 2.0  # pixels: correlation length of the jitter displacement, so the boundary is rough, not shifted


def draw(kinds: dict[str, tuple], rng: np.random.Generator) -> tuple[str, float, str]:
    """One (kind, level, strength) from a `KINDS[dataset][copy_kind]` dict, mild with probability MILD_SHARE."""
    kind = list(kinds)[rng.integers(len(kinds))]
    strength = "mild" if rng.random() < MILD_SHARE else "strong"
    return kind, kinds[kind][strength == "strong"], strength


# ---------- 3D binary masks ----------

def noise_patches(where: np.ndarray, share: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Random patches covering `share` of the True voxels of `where`."""
    noise = ndi.gaussian_filter(rng.standard_normal(where.shape, dtype=np.float32), (0, sigma, sigma))
    return where & (noise > np.quantile(noise[where], 1 - share))


def _remove_objects(mask: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    lab, n = ndi.label(mask, np.ones((3, 3, 3), bool))
    if n == 0:
        return mask.copy()
    drop = rng.permutation(np.arange(1, n + 1))[:max(int(round(share * n)), 1)]
    return mask & ~np.isin(lab, drop)


def _merge_objects(mask: np.ndarray, pairs: int, rng: np.random.Generator, radius: int = 2) -> np.ndarray:
    """Bridge `pairs` pairs of neighbouring vesicles with a thick segment between their centres: two vesicles
    drawn as one.

    Only objects of `VESICLE_MIN` voxels or more count as vesicles, and two are joined only if they share at least one
    slice and their centres are at most `MERGE_REACH` apart, as touching vesicles are. Each vesicle joins at most one
    pair, with its nearest free neighbour, so a bridge does not cross the vesicles in between. (Until
    T027 any component above 0.2 x the median size counted, and in about half the copies a vesicle was bridged to a
    speck.)"""
    lab, n = ndi.label(mask, np.ones((3, 3, 3), bool))
    out = mask.copy()
    if n < 2:
        return out
    big = np.flatnonzero(np.bincount(lab.ravel())[1:] >= VESICLE_MIN)  # indices into the labels 1..n
    if len(big) < 2:
        return out
    centres = np.array(ndi.center_of_mass(mask, lab, big + 1))
    boxes = ndi.find_objects(lab)
    z0 = np.array([boxes[i][0].start for i in big])
    z1 = np.array([boxes[i][0].stop for i in big])
    d = np.linalg.norm(centres[:, None] - centres[None], axis=-1)
    d[np.minimum(z1[:, None], z1[None]) <= np.maximum(z0[:, None], z0[None])] = np.inf  # no slice in common
    d[d > MERGE_REACH] = np.inf
    np.fill_diagonal(d, np.inf)
    for i in rng.permutation(len(big)):
        if pairs <= 0:
            break
        j = int(np.argmin(d[i]))
        if not np.isfinite(d[i, j]):  # no free neighbour near enough and sharing a slice (or i is already taken)
            continue
        d[[i, j], :] = d[:, [i, j]] = np.inf  # both are taken
        a, b = centres[i], centres[j]
        steps = int(np.ceil(np.linalg.norm(b - a))) + 1
        line = np.zeros(mask.shape, bool)
        pts = np.round(a + np.linspace(0, 1, steps)[:, None] * (b - a)).astype(int)
        line[tuple(pts.T)] = True
        out |= ndi.binary_dilation(line, ndi.generate_binary_structure(3, 1), iterations=radius)
        pairs -= 1
    return out


def _drop_region(mask: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Remove every label in a box over all z, centred in-plane on a random labelled voxel, covering `share` of the
    in-plane area (clipped at the edges)."""
    out = mask.copy()
    on = np.flatnonzero(mask)
    if on.size == 0:
        return out
    _, cy, cx = np.unravel_index(rng.choice(on), mask.shape)
    hy = int(round(np.sqrt(share) * mask.shape[1] / 2))
    hx = int(round(np.sqrt(share) * mask.shape[2] / 2))
    out[:, max(cy - hy, 0):cy + hy, max(cx - hx, 0):cx + hx] = False
    return out


def _displacement(shape: tuple[int, int], amp: float, rng: np.random.Generator) -> np.ndarray:
    """In-plane sample coordinates moved by a smooth random field: std `amp` pixels per axis, correlation
    `JITTER_SIGMA` pixels."""
    coords = np.indices(shape, dtype=np.float32)
    for ax in range(2):
        f = ndi.gaussian_filter(rng.standard_normal(shape, dtype=np.float32), JITTER_SIGMA)
        coords[ax] += f * (amp / max(float(f.std()), 1e-6))
    return coords


def _jitter_3d(mask: np.ndarray, amp: float, rng: np.random.Generator) -> np.ndarray:
    """Rough boundaries with the same voxel count: each slice's signed distance is sampled at displaced points, then
    cut at the level that keeps the count. Only a band around the boundary can change (the displacement rarely
    exceeds 4 x `amp`), so the far inside and outside are kept as they are."""
    reach = 4 * amp + 2
    keep = mask.copy()
    band_z, band_yx, band_v = [], [], []
    for z in np.flatnonzero(mask.reshape(mask.shape[0], -1).any(1)):
        m = mask[z]
        sdf = (ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)).astype(np.float32)
        band = np.abs(sdf) <= reach
        keep[z][band] = False
        coords = _displacement(m.shape, amp, rng)
        warped = ndi.map_coordinates(sdf, [c[band] for c in coords], order=1, mode="nearest")
        band_z.append(np.full(warped.size, z))
        band_yx.append(np.flatnonzero(band))
        band_v.append(warped)
    if not band_v:
        return mask.copy()
    z, yx, v = np.concatenate(band_z), np.concatenate(band_yx), np.concatenate(band_v)
    k = int(mask.sum() - keep.sum())  # voxels the band must hold to keep the count
    out = keep
    if k > 0:
        top = np.argpartition(-v, k - 1)[:k] if k < v.size else np.arange(v.size)
        y, x = np.unravel_index(yx[top], mask.shape[1:])
        out[z[top], y, x] = True
    return out


def _fill_rings(mask: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """A share of the vesicles (objects of `VESICLE_MIN` voxels or more) drawn as solid disks: holes filled in-plane,
    slice by slice."""
    lab, n = ndi.label(mask, np.ones((3, 3, 3), bool))
    out = mask.copy()
    big = np.flatnonzero(np.bincount(lab.ravel())[1:] >= VESICLE_MIN) + 1
    if big.size == 0:
        return out
    boxes = ndi.find_objects(lab)
    for i in rng.permutation(big)[:max(int(np.ceil(share * big.size)), 1)]:
        box = boxes[i - 1]
        for k, plane in enumerate(lab[box] == i):
            out[box][k] |= ndi.binary_fill_holes(plane)
    return out


def damage_3d(mask: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    if kind == "miss":
        return mask & ~noise_patches(mask, level, PATCH, rng)
    if kind == "add":
        return mask | noise_patches(~mask, level, PATCH, rng)
    if kind == "erode":
        return ndi.binary_erosion(mask, CROSS, iterations=level, border_value=1)
    if kind == "dilate":
        return ndi.binary_dilation(mask, CROSS, iterations=level)
    if kind == "speckle":
        return mask ^ noise_patches(np.ones_like(mask), level, SPECK, rng)
    if kind == "shift":
        dy, dx = rng.permutation([level, 0]) * rng.choice([-1, 1])
        padded = np.pad(mask, ((0, 0), (level, level), (level, level)), mode="edge")
        return padded[:, level + dy:level + dy + mask.shape[1], level + dx:level + dx + mask.shape[2]]
    if kind == "remove_vesicle":
        return _remove_objects(mask, level, rng)
    if kind == "merge_vesicles":
        return _merge_objects(mask, int(level), rng)
    if kind == "class_dropped":
        return _drop_region(mask, level, rng)
    if kind == "boundary_jitter":
        return _jitter_3d(mask, level, rng)
    if kind == "filled_ring":
        return _fill_rings(mask, level, rng)
    raise ValueError(f"unknown 3D damage {kind!r}")


# ---------- 2D FIB-SEM labels ----------

def damage_fibsem(label: np.ndarray, kind: str, level: float, rng: np.random.Generator,
                  pixel_nm: float) -> np.ndarray:
    from hack.features import fibsem_damage as D

    blobs = {"crack_in_vacuum": (_CRACK, _VAC), "crack_in_bulk": (_CRACK, _BG),
             "vacuum_in_bulk": (_VAC, _BG), "bg_in_lamella": (_BG, _LAM)}
    grows = {"lamella_eats_gis": (_LAM, _GIS), "gis_over_lamella": (_GIS, _LAM),
             "vacuum_eats_lamella": (_VAC, _LAM), "lamella_into_vacuum": (_LAM, _VAC)}
    if kind in blobs:
        return D.blob(label, *blobs[kind], level, pixel_nm, rng)
    if kind in grows:
        return D.grow(label, *grows[kind], max(int(round(level / pixel_nm)), 1))
    if kind == "speckle":
        return D.speckle(label, int(level), 100, pixel_nm, rng)
    if kind == "cracks_deleted":
        return D.remove(label, _CRACK, _LAM, level, rng)
    if kind == "crack_as_vacuum":
        return D.remove(label, _CRACK, _VAC, level, rng)
    dropped = {"class_dropped_gis": (_GIS, _LAM), "class_dropped_vacuum": (_VAC, _BG)}
    if kind in dropped:
        cls, into = dropped[kind]
        return np.where(label == cls, np.asarray(into, label.dtype), label)
    if kind == "boundary_jitter":  # nearest-neighbour warp: every class boundary roughened, areas about the same
        coords = _displacement(label.shape, level / pixel_nm, rng)
        return ndi.map_coordinates(label, coords, order=0, mode="nearest").astype(label.dtype)
    raise ValueError(f"unknown FIB-SEM damage {kind!r}")


# ---------- the interface ----------

def damage(label: np.ndarray, kind: str, level: float, rng: np.random.Generator,
           pixel_nm: float | None = None) -> np.ndarray:
    """A damaged copy of `label`: 3D bool mask, or 2D FIB-SEM class label (then `pixel_nm` is needed)."""
    if label.ndim == 3:
        return damage_3d(np.asarray(label, bool), kind, level, rng)
    if pixel_nm is None:
        raise ValueError("a 2D FIB-SEM label needs pixel_nm")
    return damage_fibsem(label, kind, level, rng, pixel_nm)


def misregister(label: np.ndarray, kind: str, level: float, rng: np.random.Generator,
                pixel_nm: float | None = None) -> np.ndarray:
    """The label moved against the image, in-plane: `shift` by `level` pixels (nm when `pixel_nm` is given) in a
    random direction, or `rotate` by `level` degrees either way about the centre. Edges are filled from the label's
    own border, so the size hardly changes."""
    axes = (label.ndim - 2, label.ndim - 1)
    if kind == "shift":
        px = level / pixel_nm if pixel_nm else level
        angle = rng.uniform(0, 2 * np.pi)
        shift = [0.0] * label.ndim
        shift[axes[0]], shift[axes[1]] = px * np.sin(angle), px * np.cos(angle)
        out = ndi.shift(label.astype(np.uint8), shift, order=0, mode="nearest")
    elif kind == "rotate":
        out = ndi.rotate(label.astype(np.uint8), level * rng.choice([-1, 1]), axes=axes, reshape=False, order=0,
                         mode="nearest")
    else:
        raise ValueError(f"unknown misregistration {kind!r}")
    return out.astype(label.dtype)


def _spread(image: np.ndarray) -> tuple[float, float, float]:
    """1st percentile, 99th percentile and interquartile range, on a subsample."""
    sample = np.asarray(image).ravel()[:: max(image.size // 2_000_000, 1)]
    p1, q1, q3, p99 = np.percentile(sample, [1, 25, 75, 99])
    return float(p1), float(p99), float(q3 - q1)


def vary_image(image: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    """A float32 copy of a 2D or 3D image, changed in a way that is not an error of any label.

    - `noise`: Gaussian noise, `level` x the interquartile range;
    - `blur`: in-plane Gaussian blur of `level` pixels;
    - `gamma`: exponent `level` or 1/`level` (at random) on the 1-99 % range, values outside it kept;
    - `drift`: a smooth additive field, peak `level` x the interquartile range.
    """
    image = np.asarray(image, dtype=np.float32)
    lo, hi, iqr = _spread(image)
    if kind == "noise":
        return image + rng.normal(0, level * iqr, image.shape).astype(np.float32)
    if kind == "blur":
        return ndi.gaussian_filter(image, (0,) * (image.ndim - 2) + (level, level))
    if kind == "gamma":
        g = level if rng.random() < 0.5 else 1 / level
        t = (image - lo) / max(hi - lo, 1e-12)
        inside = (t >= 0) & (t <= 1)
        out = image.copy()
        out[inside] = lo + np.power(t[inside], g) * (hi - lo)
        return out
    if kind == "drift":
        coarse = rng.standard_normal((3,) * image.ndim)
        field = ndi.zoom(coarse, [n / 3 for n in image.shape], order=3, mode="nearest")[
            tuple(slice(0, n) for n in image.shape)]
        field = field / max(np.abs(field).max(), 1e-12)
        return image + (level * iqr * field).astype(np.float32)
    raise ValueError(f"unknown image change {kind!r}")
