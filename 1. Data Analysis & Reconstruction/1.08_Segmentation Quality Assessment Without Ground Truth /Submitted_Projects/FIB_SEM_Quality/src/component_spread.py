"""How much does each component vary between the candidates of one image,
against how much it varies between images? Reads no key.

A component whose within-image spread is small against its between-image
spread cannot rank the candidates of an image, however well it behaves
elsewhere. This is the diagnostic that explains the real-data failure.

    python3 -P src/component_spread.py --scores results/real_scores.csv \
        --out results/real_component_spread.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json

import numpy as np

COLS = ("bge", "cnr", "rca", "shp", "cons", "Q")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(a.scores)):
        by[r["image_id"]].append(r)

    out = {}
    print(f"{'component':10s} {'within-image sd':>16s} {'between-image sd':>17s} "
          f"{'ratio':>7s}   n={len(by)} images")
    for c in COLS:
        try:
            within = [np.std([float(r[c]) for r in rs]) for rs in by.values()]
            between = float(np.std([np.mean([float(r[c]) for r in rs])
                                    for rs in by.values()]))
        except (ValueError, KeyError):
            continue
        w = float(np.mean(within))
        out[c] = {"within_image_sd": w, "between_image_sd": between,
                  "ratio_within_over_between": w / between if between else None,
                  "n_images": len(by)}
        print(f"{c:10s} {w:16.4f} {between:17.4f} {w/between:7.2f}")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
