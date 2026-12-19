"""Fixed-repeat image warp for validation or a disjoint training augmentation."""

from pathlib import Path

import numpy as np
import tifffile
from exchange import coords, image, inputs, points, write
from geometry import geometry
from scipy.ndimage import map_coordinates


def warp(src, dst, train=False):
    labels = points(src / "labels.csv")
    yy, xx = np.mgrid[:256, :256]
    ims, atoms = [], []
    (dst / "images").mkdir(parents=True, exist_ok=True)
    for m in inputs(src)[slice(0, 180) if train else slice(180, 200)]:
        key = m["image_id"]
        group = labels[key]
        g = coords(group)
        layer = np.array([int(r["layer"][1:]) for r in group])
        px = float(m["pixel_A"])
        n = geometry(g, layer, px)[-1]
        z = g @ n
        ids = np.argsort(z)
        parts = np.split(ids, np.flatnonzero(np.diff(z[ids]) > 6) + 1)
        centers = np.array([z[a].mean() for a in parts])
        im = image(src, m)
        for amp in (
            [int(key) % 41 - 20]
            if train
            else (0, -1, 1, -2, 2, -5, 5, -10, 10, -20, 20)
        ):
            shift = amp * (3 - layer) / 4 / (100 * px)
            values = np.array([shift[a[0]] for a in parts])
            d = np.interp(xx * n[0] + yy * n[1], centers + values, values)
            result = (
                map_coordinates(
                    im, [yy - d * n[1], xx - d * n[0]], order=3, mode="reflect"
                )
                if amp
                else im
            )
            idx = f"warp_{key}_{amp}"
            name = f"images/{idx}.tif"
            tifffile.imwrite(dst / name, result)
            ims.append([idx, name, px, "organizer", "beta", "gap", amp, key])
            for i, ((x, y), r) in enumerate(zip(g + shift[:, None] * n, group)):
                atoms.append([idx, x, y, r["site"], r["layer"], i])
    write(dst / "labels.csv", "image_id x_px y_px site layer atom_id", atoms)
    write(
        dst / "inputs.csv",
        "image_id file pixel_A geometry_id phase change delta_pm replicate",
        ims,
    )


if __name__ == "__main__":
    import sys

    warp(*map(Path, sys.argv[1:]))
