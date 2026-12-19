"""Pixel-only SEM input validation and task dispatch."""
import os
from pathlib import Path

import numpy as np
from PIL import Image


def read_plane(path: Path, mask=False):
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"{path.name} contains more than one plane.")
        x = np.array(image)
    if (
        x.shape != (1024, 1536)
        or x.dtype.kind not in "biuf"
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            f"{path.name} must be a finite, single-channel 1536 × 1024 image."
        )
    if mask:
        if x.dtype.kind not in "biu" or x.min() < 0 or x.max() > 4:
            raise ValueError(f"{path.name} must use integer class IDs 0 through 4.")
        return x.astype("uint8", copy=False)
    return x


def run(args):
    if not (Path(__file__).parent / "segtrust/v3/calibration.json").is_file():
        raise ValueError("Install the 2D weights first with python run.py weights.")
    os.environ["SEGTRUST_CPU_ONLY"] = "1"
    image = read_plane(args.image)
    masks = np.stack([read_plane(p, mask=True) for p in args.masks])
    from sem.common import verify

    verify()
    if args.task == "rank":
        from sem.rank import run as predict
    else:
        from sem.review import run as predict
    return predict(image, masks, args.out)
