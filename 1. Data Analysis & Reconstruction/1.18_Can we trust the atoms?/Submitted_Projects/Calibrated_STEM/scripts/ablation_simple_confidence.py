"""ABLATION (post-hoc, declared): how much of the image-confidence gain is the trust layer?

Same detections as the ``heatmap`` method (U-Net ensemble peaks), but the image confidence is
replaced by a simple, trust-layer-free score: the mean U-Net heatmap height at the reported
columns (column confidence = heatmap height). Written as ``heatmap-simple`` and scored with the
official evaluator, so its selective curve / AURC can be compared with ``heatmap`` (same
detections, trust-layer confidence). Full-coverage detection is identical by construction.
"""

import argparse
import csv
from collections import defaultdict

import numpy as np

from trustatoms import pipeline
from trustatoms.data import ROOT, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    pdir = ROOT / "outputs" / "predictions" / f"{args.dataset}-{args.split}"
    rows = defaultdict(list)
    for r in csv.DictReader(open(pdir / "heatmap.csv", newline="")):
        rows[r["image_id"]].append(r)
    pipeline.load_state()
    net = pipeline._unet("heatmap")
    out = []
    for meta, image, _ in load_split(args.dataset, args.split):  # references are not used
        heat, _ = net(image)
        rr = rows[meta["image_id"]]
        pts = [(float(r["x"]), float(r["y"])) for r in rr if r["x"] != ""]
        if pts:
            xy = np.array(pts)
            c = np.clip(np.rint(xy[:, 0]).astype(int), 0, heat.shape[1] - 1)
            rw = np.clip(np.rint(xy[:, 1]).astype(int), 0, heat.shape[0] - 1)
            h = np.clip(heat[rw, c], 0, 1)
            ic = float(h.mean())
            for (x, y), hv in zip(pts, h):
                out.append([meta["image_id"], f"{x:.4f}", f"{y:.4f}", f"{hv:.5f}", f"{ic:.6f}"])
        else:
            out.append([meta["image_id"], "", "", "", "0.000000"])
    with open(pdir / "heatmap-simple.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "x", "y", "confidence", "image_confidence"])
        w.writerows(out)
    print(args.dataset, "->", pdir / "heatmap-simple.csv", len(rows), "images")


if __name__ == "__main__":
    main()
