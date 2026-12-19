"""Export supplied training data to the shared CSV contract."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path, fields, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields.split())
        writer.writerows(data)


def inputs(folder):
    records = rows(Path(folder) / "inputs.csv")
    assert len(set(m["image_id"] for m in records)) == len(records)
    return records


def image(folder, meta):
    im = tifffile.imread(Path(folder) / meta["file"]).astype("f")
    if im.shape != (256, 256) or not np.isfinite(im).all():
        raise ValueError(meta["image_id"])
    return im


def points(path):
    groups = defaultdict(list)
    for r in rows(path):
        groups[r["image_id"]].append(r)
    return groups


def coords(group):
    p = np.array([(float(r["x_px"]), float(r["y_px"])) for r in group]).reshape(-1, 2)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite coordinates")
    return p


def export(src, dst):
    recipe = json.loads((src / "recipe.json").read_text())
    assert recipe["source_cif"].startswith("beta") and recipe["pixel_A"] == 0.099172
    write(
        dst / "inputs.csv",
        "image_id file pixel_A geometry_id phase change delta_pm replicate",
        (
            (
                r["image_id"],
                src / r["file"],
                recipe["pixel_A"],
                "organizer",
                "beta",
                "none",
                0,
                r["image_id"],
            )
            for r in rows(src / "meta.csv")
        ),
    )
    fields = "image_id x_px y_px site layer"
    write(
        dst / "labels.csv",
        fields,
        ([r[k] for k in fields.split()] for r in rows(src / "labels.csv")),
    )


if __name__ == "__main__":
    import sys

    export(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
