"""Score our segmentation against hand-drawn COCO annotations (CPTsample/annotations.json).

    python scripts/eval_coco.py data/raw/HRAFM-exp-images/CPTsample
    python scripts/eval_coco.py data/raw/HRAFM-exp-images/CPTsample --min-area 200 --sigma 2

Reports per image and overall:
  - detection precision / recall / F1 at IoU >= 0.5 (one-to-one greedy matching)
  - mean IoU of matched molecules
  - counts per annotated category (e.g. CPT vs PP)
Writes results/eval_coco/<folder>_eval.csv and overlay PNGs (GT green, ours red).
Also saves one crop per annotated molecule to results/eval_coco/crops/<category>/ for
training a classifier later.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.draw import polygon as draw_polygon
from skimage.transform import resize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hrafm.io import load_image  # noqa: E402
from hrafm.analysis import preprocess, segment  # noqa: E402


def gt_masks(anns: list[dict], shape: tuple[int, int]) -> list[np.ndarray]:
    masks = []
    for a in anns:
        m = np.zeros(shape, bool)
        for poly in a.get("segmentation") or []:
            xs, ys = np.array(poly[0::2]), np.array(poly[1::2])
            rr, cc = draw_polygon(ys, xs, shape)
            m[rr, cc] = True
        if not m.any():  # fall back to the box
            x, y, w, h = (int(round(v)) for v in a["bbox"])
            m[max(y, 0): y + h, max(x, 0): x + w] = True
        masks.append(m)
    return masks


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def to_box(m: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(m)
    b = np.zeros_like(m)
    if len(ys):
        b[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1] = True
    return b


def match(gt: list[np.ndarray], pred: list[np.ndarray], thr: float = 0.5):
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)),
                   reverse=True)
    used_g, used_p, matched = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_g or j in used_p:
            continue
        used_g.add(i); used_p.add(j); matched.append((i, j, v))
    return matched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--ann", default="annotations.json")
    ap.add_argument("--out", default="results/eval_coco")
    ap.add_argument("--min-area", type=int, default=60)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    folder, out = Path(args.folder), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    coco = json.loads((folder / args.ann).read_text())
    cats = {c["id"]: c.get("name", str(c["id"])) for c in coco.get("categories", [])}
    by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    print(f"{len(coco['images'])} images, {len(coco['annotations'])} annotations, categories: {cats}")
    print("annotations per category:",
          dict(Counter(cats.get(a['category_id'], a['category_id']) for a in coco['annotations'])))

    rows, tp_all, fp_all, fn_all, ious, tpb_all = [], 0, 0, 0, [], []
    for im in coco["images"]:
        path = folder / Path(im["file_name"]).name
        if not path.exists():
            print("missing:", path.name); continue
        raw = load_image(path)
        H, W = im.get("height", raw.shape[0]), im.get("width", raw.shape[1])
        if raw.shape != (H, W):  # annotation coordinates refer to (H, W)
            raw = resize(raw, (H, W), preserve_range=True, anti_aliasing=True)
        img = preprocess(raw, sigma=args.sigma)
        raw_f = np.asarray(raw, dtype=np.float32)
        labels, mols = segment(img, min_area=args.min_area)
        pred = [labels == m.id for m in mols]
        anns = by_img.get(im["id"], [])
        gt = gt_masks(anns, (H, W))
        m = match(gt, pred, args.iou)                                   # outline overlap
        mb = match([to_box(g) for g in gt], [to_box(q) for q in pred], args.iou)  # box overlap
        tp, fp, fn = len(m), len(pred) - len(m), len(gt) - len(m)
        tp_all += tp; fp_all += fp; fn_all += fn; ious += [v for *_, v in m]
        tpb_all.append(len(mb))
        rows.append({"file": path.name, "gt": len(gt), "pred": len(pred), "tp": tp,
                     "fp": fp, "fn": fn, "tp_box": len(mb),
                     "mean_iou": np.mean([v for *_, v in m]) if m else 0.0})

        # crops per category, for a classifier later
        for a in anns:
            x, y, w, h = (int(round(v)) for v in a["bbox"])
            c = img[max(y, 0): y + h, max(x, 0): x + w]
            if c.size:
                lab = str(cats.get(a["category_id"], a["category_id"]))
                d = out / "crops" / lab
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"{path.stem}_{a['id']}.npy", c)
                # unsmoothed crop with 25% context, for vision models
                px, py = int(0.25 * w), int(0.25 * h)
                cr = raw_f[max(y - py, 0): y + h + py, max(x - px, 0): x + w + px]
                d2 = out / "crops_raw" / lab
                d2.mkdir(parents=True, exist_ok=True)
                np.save(d2 / f"{path.stem}_{a['id']}.npy", cr)

        # overlay
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(img, cmap="gray")
        for g in gt:
            ax.contour(g, levels=[0.5], colors="lime", linewidths=1)
        for p in pred:
            ax.contour(p, levels=[0.5], colors="red", linewidths=0.8)
        ax.set_title(f"{path.name[:40]}\nGT={len(gt)} ours={len(pred)} TP={tp}", fontsize=7)
        ax.axis("off")
        fig.savefig(out / f"{path.stem}_eval.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(out / f"{folder.name}_eval.csv", index=False)
    p = tp_all / max(tp_all + fp_all, 1)
    r = tp_all / max(tp_all + fn_all, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    print(f"\nIoU>={args.iou}: precision {p:.2f}  recall {r:.2f}  F1 {f1:.2f}  "
          f"mean IoU {np.mean(ious) if ious else 0:.2f}  (TP {tp_all}, FP {fp_all}, FN {fn_all})")
    n_gt, n_pred, tpb = df["gt"].sum(), df["pred"].sum(), sum(tpb_all)
    pb, rb = tpb / max(n_pred, 1), tpb / max(n_gt, 1)
    print(f"box IoU>={args.iou}:  precision {pb:.2f}  recall {rb:.2f}  F1 {2*pb*rb/max(pb+rb,1e-9):.2f}")
    print(f"per-image table: {out / (folder.name + '_eval.csv')}")


if __name__ == "__main__":
    main()
