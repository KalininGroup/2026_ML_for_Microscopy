"""Structure features of a mask: components, fragments per size class, holes, foreground fraction.

Works on 2D and 3D masks alike. The foreground is labelled once with full connectivity (8 in 2D, 26 in 3D)
and the background once with face connectivity (4 in 2D, 6 in 3D), the complementary pair, so that a
diagonal gap never counts both as a link and as a hole.

Size classes, for a dataset-specific threshold `small` (voxels or pixels):
- tiny fragment: fewer than `small // 10`,
- fragment: fewer than `small` (tiny ones included),
- object: at least `small`.

A hole is a background component that does not touch the border of the array. In 3D a ring that is open
at the top or bottom of the volume is not a hole; a closed shell is one.

    feats = structure_features(mask, small=500)             # dict of floats, names in DIRECTION
    feats = class_structure_features(label, small=50)       # multi-class 2D label (FIB-SEM): one set per class
    emap = fragment_map(mask, small=500)                    # float32 error map, 0 = confident
    emap = fragment_map(mask, small=500, max_hole=500)      # the same, holes of 500 voxels or more left out

What each feature measures, and its expected direction (`DIRECTION`, +1 = higher is better):
- `fg_fraction` (+1): foreground share. Rewards bigger masks; on this data that is a trap (HANDOFF_3D.md 6).
- `n_components` (-1): all foreground components.
- `n_objects` (+1): components of at least `small`. More vesicles found is better, unless merged or spurious.
- `n_fragments` (-1), `n_tiny` (-1): components below `small`, below `small // 10`.
- `frag_share` (-1): fragments / components.
- `frag_voxel_share` (-1): voxels in fragments / foreground voxels. Less sensitive to a few specks than counts.
- `largest_share` (+1): largest component / foreground. Near 1 for one-piece tissue; for vesicles the
  expected sign is the other way (a large share means merged vesicles).
- `obj_size_cv` (-1): coefficient of variation of the object sizes. Vesicles are similar in size; merges
  and partial vesicles spread it.
- `n_holes` (-1), `hole_voxel_share` (-1): enclosed background components, and their voxels over
  foreground plus holes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

DIRECTION: dict[str, int] = {
    "fg_fraction": +1,
    "n_components": -1,
    "n_objects": +1,
    "n_fragments": -1,
    "n_tiny": -1,
    "frag_share": -1,
    "frag_voxel_share": -1,
    "largest_share": +1,
    "obj_size_cv": -1,
    "n_holes": -1,
    "hole_voxel_share": -1,
}


@dataclass(frozen=True)
class Components:
    labels: np.ndarray  # int32, 0 = not part of any component
    sizes: np.ndarray  # sizes[i] = voxels of component i, sizes[0] = 0

    @property
    def n(self) -> int:
        return len(self.sizes) - 1


def _structure(ndim: int, full: bool) -> np.ndarray:
    return ndi.generate_binary_structure(ndim, ndim if full else 1)


def _border_labels(labels: np.ndarray) -> np.ndarray:
    """Labels present on any face of the array (0 included if present)."""
    faces = []
    for ax in range(labels.ndim):
        faces.append(np.take(labels, 0, axis=ax).ravel())
        faces.append(np.take(labels, -1, axis=ax).ravel())
    return np.unique(np.concatenate(faces))


def components(mask: np.ndarray, full: bool = True) -> Components:
    """Connected components of a bool mask (full connectivity by default)."""
    mask = np.asarray(mask, dtype=bool)
    lab, n = ndi.label(mask, _structure(mask.ndim, full))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    return Components(lab, sizes)


def holes(mask: np.ndarray) -> Components:
    """Background components that do not touch the border (face connectivity), relabelled 1..n."""
    mask = np.asarray(mask, dtype=bool)
    bg = components(~mask, full=False)
    keep = np.ones(bg.n + 1, bool)
    keep[0] = False
    keep[_border_labels(bg.labels)] = False
    new = np.zeros(bg.n + 1, np.int32)
    new[keep] = np.arange(1, int(keep.sum()) + 1)
    return Components(new[bg.labels], np.concatenate([[0], bg.sizes[keep]]))


def _features_from(fg_sizes: np.ndarray, hole_sizes: np.ndarray, total: int, small: int) -> dict[str, float]:
    s = fg_sizes[1:]
    h = hole_sizes[1:]
    n_fg = int(s.sum())
    frag = s < small
    obj = s[~frag]
    return {
        "fg_fraction": n_fg / total,
        "n_components": float(len(s)),
        "n_objects": float(len(obj)),
        "n_fragments": float(frag.sum()),
        "n_tiny": float((s < max(small // 10, 1)).sum()),
        "frag_share": float(frag.mean()) if len(s) else 0.0,
        "frag_voxel_share": float(s[frag].sum() / n_fg) if n_fg else 0.0,
        "largest_share": float(s.max() / n_fg) if n_fg else 0.0,
        "obj_size_cv": float(obj.std() / obj.mean()) if len(obj) > 1 else 0.0,
        "n_holes": float(len(h)),
        "hole_voxel_share": float(h.sum() / (n_fg + h.sum())) if n_fg else 0.0,
    }


def structure_features(mask: np.ndarray, small: int) -> dict[str, float]:
    """All structure features of one bool mask (2D or 3D). Labels the foreground and background once each."""
    mask = np.asarray(mask, dtype=bool)
    fg = components(mask)
    sizes = fg.sizes
    del fg  # free the label array before labelling the background (placenta: 537 MB each)
    return _features_from(sizes, holes(mask).sizes, mask.size, small)


def class_structure_features(label: np.ndarray, small: int, classes: list[int] | None = None) -> dict[str, float]:
    """Structure features of each class of a multi-class label (e.g. FIB-SEM 0-4), named `c<k>_<feature>`.

    `classes` defaults to every non-zero value present; a class absent from the label gets the features
    of an empty mask, so that all labels of one image get the same columns when `classes` is given.
    """
    label = np.asarray(label)
    if classes is None:
        classes = [int(k) for k in np.unique(label) if k != 0]
    out = {}
    for k in classes:
        for name, v in structure_features(label == k, small).items():
            out[f"c{k}_{name}"] = v
    return out


def fragment_map(mask: np.ndarray, small: int, max_hole: int | None = None) -> np.ndarray:
    """Error map of the structure: float32, same shape as the mask, 0 = confident.

    Fragment voxels get `1 - size / small` (a single voxel is near 1, a fragment just under `small` near 0);
    hole voxels get 1. Everything else is 0. With `max_hole`, only holes smaller than `max_hole` voxels are flagged:
    a large enclosed space is more often anatomy (a placenta blood space, a vesicle lumen) than an error.
    """
    mask = np.asarray(mask, dtype=bool)
    fg = components(mask)
    value = np.where(fg.sizes < small, 1.0 - fg.sizes / small, 0.0).astype(np.float32)
    value[0] = 0.0
    out = value[fg.labels]
    del fg
    h = holes(mask)
    flag = np.ones(len(h.sizes), bool) if max_hole is None else h.sizes < max_hole
    flag[0] = False
    out[flag[h.labels]] = 1.0
    return out
