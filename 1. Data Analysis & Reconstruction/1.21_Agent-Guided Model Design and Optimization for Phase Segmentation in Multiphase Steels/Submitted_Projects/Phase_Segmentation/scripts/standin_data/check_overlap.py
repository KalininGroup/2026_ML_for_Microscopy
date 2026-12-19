"""Leakage audit: find fields that show the same piece of steel.

Crops (`*_cropped_*`) are already excluded by prepare_data.py. This checks the
171 full fields against each other: two fields that overlap at some shift
(neighbouring views of one micrograph) are a leak if they land in different
splits.

Method, for every pair of fields:
1. phase correlation on 128 px thumbnails finds the best shift (cheap, all pairs);
2. pairs whose peak is clearly above the noise are re-checked at full
   resolution: the shift is refined by +-4 px, and the pixel correlation of the
   overlapping region is measured, plus how often the two masks agree there.

Unrelated fields give a pixel correlation near 0; overlapping views give 0.7-0.9.

    python check_overlap.py --bench benchmark [--min-r 0.4]

Prints one line per overlapping pair and marks pairs that cross splits.
"""

import argparse
import json
import os

import numpy as np
from PIL import Image

SIZE = 512
THUMB = 128
PEAK_MIN = 0.07      # 128-px phase-correlation peak; unrelated pairs: median ~0.03, 99.9% ~0.05
MIN_OVERLAP = 0.05   # ignore shifts that leave less than 5% of the field overlapping


def zscore(a):
    return (a - a.mean()) / (a.std() + 1e-6)


def windows(dy, dx):
    """Slices of field p and field q that cover the same pixels, for p(y, x) ~ q(y-dy, x-dx)."""
    p = (slice(max(dy, 0), SIZE + min(dy, 0)), slice(max(dx, 0), SIZE + min(dx, 0)))
    q = (slice(max(-dy, 0), SIZE + min(-dy, 0)), slice(max(-dx, 0), SIZE + min(-dx, 0)))
    return p, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="prepare_data.py's output folder")
    ap.add_argument("--min-r", type=float, default=0.4, help="report pairs with pixel correlation >= this")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.bench, "benchmark.json")))
    where = {i: name for name, ids in meta["split"].items() for i in ids}
    ids = sorted(where, key=int)
    img = {i: np.asarray(Image.open(os.path.join(args.bench, "images", i + ".png")), np.float32) for i in ids}
    lab = {i: np.asarray(Image.open(os.path.join(args.bench, "labels", i + ".png"))) for i in ids}
    fft = {i: np.fft.rfft2(zscore(np.asarray(Image.fromarray(img[i]).resize((THUMB, THUMB), Image.BILINEAR))))
           for i in ids}

    found = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            p, q = ids[a], ids[b]
            cross = fft[p] * np.conj(fft[q])
            cross /= np.abs(cross) + 1e-9
            pc = np.fft.irfft2(cross, s=(THUMB, THUMB))
            k = np.unravel_index(pc.argmax(), pc.shape)
            if pc[k] < PEAK_MIN:
                continue
            scale = SIZE // THUMB
            dy0, dx0 = [(v if v < THUMB // 2 else v - THUMB) * scale for v in k]
            best = None
            for dy in range(dy0 - scale, dy0 + scale + 1):
                for dx in range(dx0 - scale, dx0 + scale + 1):
                    wp, wq = windows(dy, dx)
                    A, B = img[p][wp], img[q][wq]
                    if A.size < SIZE * SIZE * MIN_OVERLAP:
                        continue
                    r = np.corrcoef(A.ravel(), B.ravel())[0, 1]
                    if best is None or r > best[0]:
                        best = (r, dy, dx, A.size / SIZE ** 2)
            if best is None or best[0] < args.min_r:
                continue
            r, dy, dx, overlap = best
            wp, wq = windows(dy, dx)
            la, lb = lab[p][wp], lab[q][wq]
            valid = (la != 255) & (lb != 255)
            found.append((r, p, q, dy, dx, overlap, float((la[valid] == lb[valid]).mean())))

    found.sort(reverse=True)
    print(f"{len(ids)} fields, {len(ids) * (len(ids) - 1) // 2} pairs; {len(found)} overlapping pairs")
    print("   a    b   splits        shift(dy,dx)  overlap  pixel-r  mask-agree")
    for r, p, q, dy, dx, overlap, agree in found:
        flag = "  <-- CROSSES SPLITS" if where[p] != where[q] else ""
        print(f"{p:>4} {q:>4}   {where[p]:>5}/{where[q]:<6} ({dy:4d},{dx:4d})    {overlap:5.1%}   {r:.3f}    {agree:.3f}{flag}")


if __name__ == "__main__":
    main()
