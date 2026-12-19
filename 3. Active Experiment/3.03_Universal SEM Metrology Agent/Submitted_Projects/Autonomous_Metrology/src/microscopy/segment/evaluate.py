"""Score a trained model on frames from given seeds. Runs in the `microsam` conda environment.

    PYTHONPATH=src python -m microscopy.segment.evaluate runs/sam/models/full/best.pt --seeds 7

Scores every specimen the model was trained on, one after another. Writes beside the model: test_<seeds>.json (scores)
and test_<seeds>_<specimen>.png (left: correct, right: model; the worst frames first).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from microscopy.segment.crops import LEVELS
from microscopy.segment.geometry import overlay
from microscopy.segment.train import Frames, best_device, forward, from_checkpoint, label


def iou(c: np.ndarray) -> np.ndarray:
    tp = np.diag(c).astype(float)
    total = c.sum(0) + c.sum(1) - tp
    return np.where(total > 0, tp / np.maximum(total, 1), np.nan)


def mean(v: np.ndarray) -> float | None:
    """Mean over the named classes that occur; background (first) left out."""
    return None if np.isnan(v[1:]).all() else round(float(np.nanmean(v[1:])), 4)


@torch.no_grad()
def score(model, data: Frames, numbers: dict[str, int], device: str, sheet_path: Path) -> dict:
    """Scores of one specimen. numbers: its classes and their numbers in the model."""
    names, own = list(numbers), list(numbers.values())
    n, lut = len(own), np.zeros(256, np.int64)
    lut[own] = np.arange(n)  # number in the model -> position in this specimen's list
    conf, rows = np.zeros((len(LEVELS), n, n), np.int64), []
    for i in range(len(data)):
        x, y, level, _ = data[i]
        t, q = y.numpy(), label(forward(model, x[None].to(device)), own)[0].cpu().numpy()
        c = np.bincount((lut[t] * n + lut[q]).ravel(), minlength=n * n).reshape(n, n)
        conf[level] += c
        here = [k for k in range(1, n) if c[k].sum() > 2000]  # named classes really in this frame
        rows.append((float(np.mean(iou(c)[here])) if here else 1.0, i, x[0].numpy(), t.astype(np.uint8), q.astype(np.uint8)))
    total = conf.sum(0)
    rows.sort(key=lambda r: r[0])
    pick = rows[:4] + [rows[len(rows) // 2], rows[-1]]
    sheet = Image.new("RGB", (1536, 288 * 3))
    for k, (_, _, im, t, q) in enumerate(pick):
        for j, m in enumerate((t, q)):
            sheet.paste(overlay(im, m, numbers).resize((384, 288)), (768 * (k % 2) + 384 * j, 288 * (k // 2)))
    sheet.save(sheet_path)
    return {"iou": {a: None if np.isnan(v) else round(float(v), 3) for a, v in zip(names, iou(total), strict=True)},
            "mean_iou": mean(iou(total)), "mean_iou_by_level": {k: mean(iou(conf[j])) for j, k in enumerate(LEVELS)},
            "row_percent_true_to_predicted": {names[k]: dict(zip(names, (100 * total[k] / max(total[k].sum(), 1)).round(1).tolist(), strict=True)) for k in range(n)},
            "frame_scores": [round(r[0], 3) for r in rows]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--specimen", nargs="+", help="default: all the model was trained on")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--frames", type=int, default=60, help="per specimen")
    p.add_argument("--data", type=Path, default=Path("runs/sam/train"))
    p.add_argument("--geometry", type=Path, default=Path("segmentation/geometry"))
    p.add_argument("--device", default=best_device())
    a = p.parse_args(argv)
    assert all(s % 5 for s in a.seeds), "holdout seeds must never be used here"
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    per = ck.get("specimens") or {"soimems": ck["classes"]}  # the trial model was made before there were several
    model = from_checkpoint(ck, a.device)
    stem = "test_" + "_".join(map(str, a.seeds))
    out = {"checkpoint": str(a.checkpoint), "step": ck["step"], "seeds": a.seeds, "frames_per_specimen": a.frames, "specimens": {}}
    for sp in a.specimen or per:
        data = Frames(a.data, a.geometry, {sp: per[sp]}, a.seeds, a.frames, fixed=True)
        r = out["specimens"][sp] = score(model, data, per[sp], a.device, a.checkpoint.parent / f"{stem}_{sp}.png")
        print(sp, json.dumps({k: r[k] for k in ("mean_iou", "iou", "mean_iou_by_level")}), flush=True)
    (a.checkpoint.parent / f"{stem}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
