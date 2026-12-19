"""Blind Dataset 3 ranking experiment. No key or training data required."""
import argparse
import csv
from contextlib import contextmanager, nullcontext
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata

from review import read, review


def evidence(image, mask):
    """Inspect the lamella and protective film. Never remove defect pixels."""
    tissue = mask == 2
    film = mask == 1
    labels, n = ndi.label(tissue, np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel(), minlength=2)[1:]
    width = tissue.any(0).sum()
    coverage = (tissue.any(0) & film.any(0)).sum() / max(1, width)
    continuity = areas.max() / max(1, tissue.sum())
    # Compare brightness just across the outer specimen boundary at two scales.
    specimen = tissue | film | (mask == 3)
    y, x = np.nonzero(ndi.binary_dilation(specimen) & ~specimen)
    radius = max(1, round(min(mask.shape) / 256))
    contrast = 0.
    if len(y):
        smooth = ndi.gaussian_filter(specimen.astype(float), radius)
        dy, dx = (d[y, x] for d in np.gradient(smooth))
        norm = np.maximum(np.hypot(dx, dy), 1e-9)
        for distance in (radius + 1, 3 * radius + 1):
            yy = np.rint(distance * dy / norm).astype(int)
            xx = np.rint(distance * dx / norm).astype(int)
            ok = ((y >= abs(yy)) & (y + abs(yy) < mask.shape[0]) &
                  (x >= abs(xx)) & (x + abs(xx) < mask.shape[1]))
            a, b = (y+yy)[ok], (x+xx)[ok]
            c, d = (y-yy)[ok], (x-xx)[ok]
            valid = specimen[a, b] & ~specimen[c, d]
            if valid.any():
                contrast += .5 * np.median(abs(image[a,b] - image[c,d])[valid])
    return dict(coverage=float(coverage), continuity=float(continuity),
                contrast=float(contrast), components=int(n),
                lamella_px=int(tissue.sum()), defect_px=int((mask == 3).sum()))


def rank_masks(image, masks):
    if len(masks) != 4 or image.ndim != 2 or min(image.shape) < 2:
        raise ValueError("Expected one 2D image and four masks")
    if any(m.dtype.kind not in "uib" or m.min() < 0 or m.max() > 4 for m in masks):
        raise ValueError("Invalid Dataset 3 class ID")
    base, heat = review(image, masks)
    lo, hi = np.percentile(image, [1, 99])
    grey = np.clip((image.astype(float) - lo) / max(1., hi - lo), 0., 1.)
    rows = []
    for old in sorted(base, key=lambda r: r["candidate"]):
        k = old["candidate"] - 1
        rows.append(dict(label="ABCD"[k], peer=old["mean_peer_dice"],
                         edge=old["edge_support"], starter=old["score"],
                         **evidence(grey, masks[k])))
    # Within-image midranks give tied measurements equal credit.
    def points(field):
        return (rankdata([r[field] for r in rows]) - 1) / 3
    shape = (points("coverage") + points("continuity")) / 2
    combined = (2 * points("peer") + points("contrast") + shape) / 4
    for i, r in enumerate(rows):
        r.update(shape=float(shape[i]), score=float(combined[i]) if r["lamella_px"] else -1.)
    return sorted(rows, key=lambda r: -r["score"]), heat


def run(root, out):
    with (root / "data.csv").open(encoding="utf-8-sig") as f:
        items = list(csv.DictReader(f))
    with dataset_reader(root) as load:
        write_run(items, load, out)


@contextmanager
def dataset_reader(root):
    """Read one manifest row from the archive or the extracted dataset."""
    source = ZipFile(root / "data.zip") if (root / "data.zip").exists() else nullcontext()
    with source as archive:
        def load(item):
            def pixels(field):
                name = item.get(field)
                if not name:
                    raise ValueError(f"Missing {field} for {item.get('image_id')}")
                if archive is not None:
                    return read(BytesIO(archive.read(name)))
                path = (root / name).resolve()
                if root.resolve() not in path.parents:
                    raise ValueError("Path escapes the dataset folder")
                return read(path)

            return pixels("image"), [pixels("label_" + k) for k in "ABCD"]

        yield load


def write_run(items, load, out):
    """Score both archived and extracted inputs with identical slot and tie rules."""
    out.mkdir(parents=True, exist_ok=False)
    queue = []
    with (out / "ranking.csv").open("w", newline="") as f:
        writer = None
        for item in items:
            image, masks = load(item)
            rows, heat = rank_masks(image, masks)
            batch = next((s for s in item["image"].split("/") if s.startswith("batch_")), "")
            ident = item["image_id"]
            gap = rows[0]["score"] - rows[1]["score"]
            queue.append((ident, gap, float(heat.mean()), rows[0]["score"] < 0))
            for i, row in enumerate(rows, 1):
                record = dict(image_id=ident, batch=batch, bits=image.itemsize*8, rank=i, **row)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
    with (out / "priority.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "gap", "mean_disagreement", "no_lamella_in_any"])
        w.writerows(sorted(queue, key=lambda q: (not q[3], q[1], -q[2])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
