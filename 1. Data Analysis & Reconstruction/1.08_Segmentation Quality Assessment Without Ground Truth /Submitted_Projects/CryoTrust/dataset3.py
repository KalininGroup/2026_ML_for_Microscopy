"""Rank Dataset 3 directly from the Zenodo archive without consulting the key."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from review import read, review


def rank(root, out, limit=None):
    with (root / "data.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))[:limit]
    with ZipFile(root / "data.zip") as archive:
        def load(name):
            return read(BytesIO(archive.read(name)))

        out.mkdir(parents=True, exist_ok=False)
        queue = []
        with (out / "ranking.csv").open("w", newline="") as f:
            writer = None
            for item in records:
                ident = item["image_id"]
                if not ident.replace("_", "").isalnum():
                    raise ValueError("Invalid image ID")
                rows, heat = review(load(item["image"]), [
                    load(item["label_" + letter]) for letter in "ABCD"
                ])
                margin = rows[0]["score"] - rows[1]["score"]
                queue.append((ident, margin, float(heat.mean())))
                Image.fromarray(np.rint(255 * heat).astype("uint8")).save(
                    out / (ident + ".png"))
                for position, row in enumerate(rows, 1):
                    result = dict(image_id=ident, rank=position,
                                  label="ABCD"[row.pop("candidate") - 1], **row)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(result))
                        writer.writeheader()
                    writer.writerow(result)
        with (out / "priority.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "top_two_gap", "mean_disagreement"])
            w.writerows(sorted(queue, key=lambda x: (x[1], -x[2])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    rank(args.root, args.out, args.limit)
