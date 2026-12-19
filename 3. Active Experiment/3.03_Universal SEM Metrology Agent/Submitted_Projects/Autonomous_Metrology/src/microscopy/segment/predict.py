"""Use a trained model: label every pixel of an image. Needs the `microsam` conda environment (docs/SAM_LOG.md).

    PYTHONPATH=src python -m microscopy.segment.predict model.pt image1.png image2.png --specimen asic --out runs/sam/predictions

Writes <image>_mask.png (class number per pixel, looks almost black) and <image>_overlay.png (coloured, for people).
From Python:

    model, classes = load("model.pt")
    mask = predict(model, image, "asic")    # image: 2-D uint16 or uint8 array; mask: class number per pixel

Name the specimen: a model trained on several then only uses the classes of that one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from microscopy.instrument.fixtures import load_u16
from microscopy.segment.geometry import overlay
from microscopy.segment.train import best_device, forward, from_checkpoint, label, to_tensor


def load(checkpoint: str | Path, device: str | None = None):
    """(model, {class name: number}). SAM: downloads the original weights once, then fills in the trained ones."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = from_checkpoint(ck, device or best_device())
    model.specimens = ck.get("specimens")  # {specimen: {class: number}}; the soimems trial model has none
    return model, ck["classes"]


@torch.no_grad()
def predict(model, image: np.ndarray, specimen: str | None = None) -> np.ndarray:
    """Class number of every pixel, same size as the image. Trained on 1024x768 frames, 60-220 um wide."""
    x = to_tensor(image)[None].to(next(model.parameters()).device)
    allowed = list(model.specimens[specimen].values()) if specimen and model.specimens else None
    return label(forward(model, x), allowed)[0].cpu().numpy().astype(np.uint8)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--specimen", help="soimems, asic, photonic or metalens")
    p.add_argument("--out", type=Path, default=Path("runs/sam/predictions"))
    p.add_argument("--device")
    a = p.parse_args(argv)
    model, classes = load(a.checkpoint, a.device)
    if a.specimen and model.specimens:
        classes = model.specimens[a.specimen]
    a.out.mkdir(parents=True, exist_ok=True)
    for path in a.images:
        img = load_u16(path)
        mask = predict(model, img, a.specimen)
        Image.fromarray(mask).save(a.out / f"{path.stem}_mask.png")
        overlay(img, mask, classes).save(a.out / f"{path.stem}_overlay.png")
        print(path, {n: f"{(mask == c).mean():.1%}" for n, c in classes.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
