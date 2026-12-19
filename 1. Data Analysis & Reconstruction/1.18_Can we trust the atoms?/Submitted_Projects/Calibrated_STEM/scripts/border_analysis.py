"""POST-HOC secondary analysis (decided after seeing experimental results): border convention.

All experimental false positives of the primary method lie within 4 px of the image border
and >= 9 px from any reference: the experimental references do not annotate columns cut by
the image edge, whereas the synthetic references do. This script re-scores every method
ignoring predictions AND references within ``--margin`` px of the border, identically for all
methods. It is reported separately and never replaces the official full-image score.
"""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from atoms_challenge.metrics import localization_metrics, pooled

from trustatoms.data import ROOT, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="experimental")
    ap.add_argument("--split", default="test")
    ap.add_argument("--margin", type=float, default=3.0)
    args = ap.parse_args()
    pdir = ROOT / "outputs" / "predictions" / f"{args.dataset}-{args.split}"
    data = load_split(args.dataset, args.split)
    out = {}
    for path in sorted(pdir.glob("*.csv")):
        if "." in path.stem:
            continue
        pred = defaultdict(list)
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r["x"] != "":
                    pred[r["image_id"]].append([float(r["x"]), float(r["y"])])
        rows = []
        for row, im, ref in data:
            h, w = im.shape
            inside = lambda p: (p[:, 0] >= args.margin) & (p[:, 1] >= args.margin) & (p[:, 0] <= w - 1 - args.margin) & (p[:, 1] <= h - 1 - args.margin)
            p = np.array(pred[row["image_id"]]).reshape(-1, 2)
            rows.append(localization_metrics(p[inside(p)], ref[inside(ref)], 2.0))
        s = pooled(rows)
        out[path.stem] = {k: s[k] for k in ["tp", "fp", "fn", "f1", "mean_error_px"]}
        print(f"{path.stem:20s} F1 {s['f1']:.4f} err {s['mean_error_px']:.3f} FP {s['fp']} FN {s['fn']}")
    (ROOT / "outputs" / "scores" / f"{args.dataset}-{args.split}" / f"posthoc_border{args.margin:g}.json").write_text(
        json.dumps({"note": "POST-HOC secondary analysis; see script docstring", "margin_px": args.margin, "methods": out}, indent=1))


if __name__ == "__main__":
    main()
