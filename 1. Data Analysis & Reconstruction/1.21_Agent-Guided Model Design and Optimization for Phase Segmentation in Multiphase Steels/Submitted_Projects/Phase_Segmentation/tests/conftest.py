import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


@pytest.fixture
def tiny_data(tmp_path):
    """Synthetic data root in the T1 format: bright blobs are martensite, a corner is ignore."""
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    (root / "processed" / "images").mkdir(parents=True)
    (root / "processed" / "masks").mkdir(parents=True)
    ids = [str(i) for i in range(6)]
    yy, xx = np.mgrid[:256, :256]
    for sid in ids:
        mask = np.zeros((256, 256), np.uint8)
        for _ in range(4):
            cy, cx, r = rng.integers(30, 226, 2).tolist() + [int(rng.integers(10, 30))]
            mask[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 1
        image = (90 + 60 * mask + rng.normal(0, 15, mask.shape)).clip(0, 255).astype(np.uint8)
        mask[:8, :8] = 255
        Image.fromarray(image).save(root / "processed" / "images" / f"{sid}.png")
        Image.fromarray(mask).save(root / "processed" / "masks" / f"{sid}.png")
    split = {"train": ids[:3], "val": ids[3:5], "test": ids[5:], "seed": 0,
             "source": "synthetic", "notes": "test fixture"}
    split_path = root / "split.json"
    split_path.write_text(json.dumps(split))
    return {"root": str(root), "split": str(split_path), "results": str(tmp_path / "results")}
