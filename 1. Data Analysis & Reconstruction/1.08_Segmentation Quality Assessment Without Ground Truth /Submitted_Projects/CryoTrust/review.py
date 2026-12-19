"""Review one microscopy image and one or more aligned class masks."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from tifffile import TiffFile
from scipy import ndimage as ndi


def read(path):
    # Detect TIFF by signature because archive members arrive as BytesIO.
    if hasattr(path, "read"):
        path.seek(0)
        signature = path.read(4)
        path.seek(0)
    else:
        with open(path, "rb") as stream:
            signature = stream.read(4)
    if signature in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        with TiffFile(path) as tif:
            if len(tif.pages) != 1:
                raise ValueError("Pass single 2D slices, not stacks")
            a = tif.pages[0].asarray()
    else:
        a = _read_image(path)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError(f"Expected finite grayscale or indexed pixels in {path}")
    return a


def _read_image(path):
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("Pass single 2D slices, not stacks")
        return np.asarray(im)


def review(image, masks):
    if not masks or any(m.shape != image.shape or m.dtype.kind not in "bui"
                        or m.min() < 0 for m in masks):
        raise ValueError("Use aligned, nonnegative integer class masks")
    grad = ndi.gaussian_gradient_magnitude(image.astype(float), 1)
    grad = np.clip(grad / max(np.percentile(grad, 99), 1e-12), 0, 1)
    votes = np.stack(masks)
    pairs = {}
    # Dataset 3 has five classes. Keep the general path for arbitrary IDs.
    compact = votes.size and votes.max() <= 4 and votes.dtype.kind in "bui"
    if compact:
        votes = votes.astype(np.uint8, copy=False)
        counts = np.zeros(image.shape, dtype=np.intp)
        for label in range(5):
            np.maximum(counts, (votes == label).sum(axis=0, dtype=np.intp), out=counts)
        for i, m in enumerate(votes):
            encoded = 5 * m
            for j in range(i + 1, len(votes)):
                table = np.bincount((encoded + votes[j]).ravel(), minlength=25).reshape(5, 5)
                sizes = (table.sum(0) + table.sum(1))[1:]
                present = sizes > 0
                hits = table.diagonal()[1:]
                pairs[i, j] = float(np.mean(2 * hits[present] / sizes[present])) if present.any() else 0.
    else:
        counts = np.zeros_like(image, dtype=int)
        for label in np.unique(votes):
            counts = np.maximum(counts, (votes == label).sum(axis=0))
    rows = []
    for i, m in enumerate(masks):
        edges = ndi.maximum_filter(m, 3) != ndi.minimum_filter(m, 3)
        alignment = float(grad[edges].mean()) if edges.any() else 0.
        overlaps = []
        for j, other in enumerate(masks):
            if i == j:
                continue
            if compact:
                overlaps.append(pairs[min(i, j), max(i, j)])
                continue
            dice = []
            for label in np.union1d(m, other):
                if label == 0:
                    continue
                a, b = m == label, other == label
                dice.append(2 * (a & b).sum() / (a.sum() + b.sum()))
            overlaps.append(float(np.mean(dice)) if dice else 0.)
        agreement = float(np.mean(overlaps)) if overlaps else None
        score = (alignment + agreement) / 2 if overlaps else None
        rows.append(dict(candidate=i + 1, foreground_px=int((m != 0).sum()),
                         edge_support=alignment, mean_peer_dice=agreement,
                         score=score, constant=bool(m.min() == m.max())))
    return sorted(rows, key=lambda r: -(r["score"] or 0)), 1 - counts / len(masks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("masks", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, uncertainty = review(read(args.image), [read(m) for m in args.masks])
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "review.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "mask"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, mask=args.masks[row["candidate"] - 1].name))
    if len(rows) > 1:
        Image.fromarray(np.rint(255 * uncertainty).astype("uint8")).save(
            args.out / "disagreement.png")
