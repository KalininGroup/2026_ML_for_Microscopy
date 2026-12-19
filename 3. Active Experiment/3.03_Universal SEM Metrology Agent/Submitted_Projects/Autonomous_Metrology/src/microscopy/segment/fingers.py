"""Correct the moving/fixed type of soimems comb fingers in a predicted mask, using what each finger is attached to.

The model finds fingers well but mixes up the two types. Types are decided again from the picture:
1. Take the biggest anchor or body region in view. A finger touching it has its type (anchor: fixed, body: moving).
2. A finger that visibly stops short of it is the other type.
3. If that end is outside the picture: the opposite of the nearest decided neighbour, as the types alternate.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, label


def fix_finger_types(mask: np.ndarray, classes: dict[str, int], pixel_um: float,
                     reach_um: float = 1.5, min_area_um2: float = 4.0) -> np.ndarray:
    moving, fixed = classes["moving_finger"], classes["fixed_finger"]
    fingers = (mask == moving) | (mask == fixed)
    region, kind, size = None, 0, 0
    for base, k in (("anchor", fixed), ("moving_body", moving)):
        parts, n = label(mask == classes[base])
        if n:
            areas = np.bincount(parts.ravel())[1:]
            if areas.max() > size:
                region, kind, size = parts == areas.argmax() + 1, k, areas.max()
    if region is None or not fingers.any():
        return mask.copy()
    other = fixed + moving - kind
    dist = distance_transform_edt(~region) * pixel_um
    h, w = mask.shape
    parts, n = label(fingers)
    areas = np.bincount(parts.ravel(), minlength=n + 1)
    big = [i for i in range(1, n + 1) if areas[i] * pixel_um**2 >= min_area_um2]
    if not big:
        return mask.copy()
    # all fingers are parallel: the direction of the biggest one sorts them side by side
    y, x = np.nonzero(parts == max(big, key=lambda i: areas[i]))
    across = np.linalg.eigh(np.cov(np.stack([x, y])))[1][:, 0]  # unit vector across the fingers
    info = []
    for i in big:
        y, x = np.nonzero(parts == i)
        d = dist[y, x]
        j = d.argmin()
        edge = min(x[j], y[j], w - 1 - x[j], h - 1 - y[j]) * pixel_um < reach_um
        t = kind if d[j] <= reach_um else 0 if edge else other  # 0 = its end is out of view
        info.append([float(np.median(x * across[0] + y * across[1])) * pixel_um, i, t])
    info.sort()
    # pieces of one finger lie on one line: let them share the type of the piece nearest the region
    lines: list[list] = []
    for pos, i, t in info:
        if lines and pos - lines[-1][0] < 1.5:
            lines[-1][1].append(i)
            lines[-1][2] = kind if kind in (t, lines[-1][2]) else t or lines[-1][2]
        else:
            lines.append([pos, [i], t])
    types = [t for *_, t in lines]
    known = [k for k, t in enumerate(types) if t]
    out = mask.copy()
    for k, (_, ids, t) in enumerate(lines):
        if not t and known:
            near = min(known, key=lambda q: abs(q - k))
            t = types[near] if (k - near) % 2 == 0 else fixed + moving - types[near]
        if t:
            out[np.isin(parts, ids)] = t
    return out
