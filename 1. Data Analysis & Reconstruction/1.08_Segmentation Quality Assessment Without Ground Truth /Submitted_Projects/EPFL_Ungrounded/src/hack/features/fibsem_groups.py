"""Look-alike groups of FIB-SEM images: repeat exposures of the same lamella (rule of notebook 01, section 3).

Each image becomes a 64 x 96 thumbnail (block means of the image stretched between its 0.5 and 99.5 percentiles), so
most of the SEM noise is averaged out. Two images are joined when their thumbnails correlate above 0.95, and a group is
a connected component of these links. On the 169 organiser images this gives 36 groups that hold 131 images.

Reads the images only, never a label or `key.csv`. A group is the unit of held-out folds; a singleton's group is its own
image id.

    groups = lookalike_groups()   # pd.Series image_id -> group name ("G01".. largest first, or the image id)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from hack.common import paths
from hack.features import fibsem as F

THRESHOLD = 0.95
THUMB = (64, 96)


def thumbnail(raw: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(raw[::4, ::4], [0.5, 99.5])
    disp = np.clip((raw.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
    h, w = disp.shape
    by, bx = h // THUMB[0], w // THUMB[1]
    return disp[:THUMB[0] * by, :THUMB[1] * bx].reshape(THUMB[0], by, THUMB[1], bx).mean((1, 3))


def compute_groups(ids: list[str]) -> pd.Series:
    t = np.stack([thumbnail(F.read_image(i)[0]).ravel() for i in ids])
    t = (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1e-6)
    linked = (t @ t.T) / t.shape[1] > THRESHOLD
    np.fill_diagonal(linked, False)
    _, comp = connected_components(linked, directed=False)
    size = pd.Series(comp).map(pd.Series(comp).value_counts()).to_numpy()
    order = pd.Series(comp[size > 1]).value_counts().index
    names = {g: f"G{k + 1:02d}" for k, g in enumerate(order)}
    return pd.Series([names.get(g, i) for g, i in zip(comp, ids)], index=pd.Index(ids, name="image_id"), name="group")


def lookalike_groups(refresh: bool = False) -> pd.Series:
    """Group of every image of data.csv, cached in `results/<user>/fibsem/groups.csv`."""
    cache = paths.results("fibsem", "groups.csv")
    ids = F.image_ids()
    if cache.exists() and not refresh:
        groups = pd.read_csv(cache, index_col="image_id")["group"]
        if list(groups.index) == ids:
            return groups
    groups = compute_groups(ids)
    groups.to_csv(cache)
    return groups


if __name__ == "__main__":
    g = lookalike_groups(refresh=True)
    multi = g[g.str.match(r"G\d+$")]
    print(f"{len(g)} images, {multi.nunique()} look-alike groups holding {len(multi)} images, "
          f"{len(g) - len(multi)} singletons")
