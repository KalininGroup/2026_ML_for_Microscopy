"""Inspect a real release before scoring it. Reads no key.

Checks the things that silently break a scorer or silently leak the answer:
  - are the four per-slot copies of the image byte-identical?
  - shape, dtype, channel count and label values of every mask
  - do image and mask shapes agree?
  - file sizes per slot, which must NOT be used as a score

    python3 -P src/preflight.py --labels <labels.csv> --root <dir> --limit 10
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import os

import numpy as np
import tifffile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--limit", type=int, default=10)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.labels)))
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["image_id"], []).append(r)
    ids = sorted(by)[: a.limit]

    same_image = 0
    shapes = collections.Counter()
    dtypes = collections.Counter()
    labelsets = collections.Counter()
    size_gap = []
    for iid in ids:
        recs = sorted(by[iid], key=lambda r: r["slot"])
        hs, szs = [], []
        for r in recs:
            ip = os.path.join(a.root, r["image"])
            lp = os.path.join(a.root, r["label"])
            try:
                hs.append(hashlib.sha256(open(ip, "rb").read()).hexdigest())
            except Exception as exc:
                print(f"ERROR image {iid} {r['slot']}: {exc}")
                continue
            try:
                m = np.asarray(tifffile.imread(lp))
                img = np.asarray(tifffile.imread(ip))
            except Exception as exc:
                print(f"ERROR mask {iid} {r['slot']}: {exc}")
                continue
            szs.append(os.path.getsize(lp))
            shapes[(img.shape, m.shape)] += 1
            dtypes[(str(img.dtype), str(m.dtype))] += 1
            labelsets[tuple(np.unique(m).tolist()[:12])] += 1
            if img.shape[:2] != m.shape[:2]:
                print(f"SHAPE MISMATCH {iid} {r['slot']}: "
                      f"image {img.shape} mask {m.shape}")
        if hs and len(set(hs)) == 1:
            same_image += 1
        elif hs:
            print(f"NOTE {iid}: the four per-slot image copies differ")
        if len(szs) == 4:
            size_gap.append(max(szs) - min(szs))

    print(f"\nimages inspected: {len(ids)}")
    print(f"  four per-slot image copies identical: {same_image}/{len(ids)}")
    print(f"  (image shape, mask shape): {dict(shapes)}")
    print(f"  (image dtype, mask dtype): {dict(dtypes)}")
    print(f"  mask label values seen: {dict(labelsets)}")
    if size_gap:
        print(f"  mask file-size spread within an image: "
              f"median {int(np.median(size_gap))} bytes. File size, TIFF tags "
              f"and compression are NOT inputs to the score.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
