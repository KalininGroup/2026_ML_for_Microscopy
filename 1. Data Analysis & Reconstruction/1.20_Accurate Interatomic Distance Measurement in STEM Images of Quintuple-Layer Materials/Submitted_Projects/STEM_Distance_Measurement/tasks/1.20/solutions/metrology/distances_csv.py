"""Export long-form distances for audit, including unmatched endpoints as empty cells."""

import csv
import gzip
import sys
from pathlib import Path
import numpy as np
from exchange import inputs, points, coords
from geometry import KINDS, distances, geometry, match


def export(run, split):
    folder = run / ("unet" if split in ("organizer", "warp") else "simulation") / split
    records = inputs(folder)
    if split == "organizer":
        records = records[200:]
    labels = points(folder / "labels.csv")
    files = [run / "atomap" / f"{split}.csv"] + [
        run / "unet" / split / model / "adaptive.csv" for model in ("atomap", "v0_37")
    ]
    methods = [points(p) for p in files]
    with gzip.open(run / "results" / split / "distances.csv.gz", "wt", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            "image_id geometry_id atom_a atom_b kind truth_pm atomap_pm atomap_fit_pm unet_fit_pm".split()
        )
        for m in records:
            key = m["image_id"]
            px = float(m["pixel_A"])
            group = labels[key]
            g = coords(group)
            ids = [r.get("atom_id", str(i)) for i, r in enumerate(group)]
            layer = np.array([int(r["layer"].lstrip("L")) for r in group])
            geo = geometry(g, layer, px, m["change"] != "none")
            arrays = [g] + [match(coords(p[key]), g, px)[0] for p in methods]
            lengths = [distances(a, geo, px) for a in arrays]
            for i, j, k, *values in zip(*geo[:3], *lengths, strict=True):
                out.writerow(
                    [key, m["geometry_id"], ids[i], ids[j], KINDS[k]]
                    + [float(d) if np.isfinite(d) else "" for d in values]
                )


if __name__ == "__main__":
    export(Path(sys.argv[1]), sys.argv[2])
