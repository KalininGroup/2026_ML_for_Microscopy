"""Cache frozen DINOv2 ViT-S/14 patch features for every (ROI, view) of the 3.19 data.

Image-only: per-image 1/99 percentile normalization (starter's normalize), resized to 1022 px
(73 x 73 patches), gray replicated to RGB, ImageNet mean/std. No labels touched.
Run from dl4em/michack3-reliable-sem:
  PYTHONPATH=../p7:src .venv/bin/python ../p7/sem_dino_cache.py
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from reliable_sem.core import Dataset, normalize

OUT = Path("results/p7_cache/dino")
SIDE = 1022


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)
    d = Dataset("data/processed")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    t0 = time.time()
    for r in d.regions:
        for v in ("bse_low", "bse_high", "se_low", "se_high"):
            f = OUT / f"{r['roi']}__{v}.npy"
            if f.exists():
                continue
            a = torch.tensor(normalize(d.image(r["roi"], v)), dtype=torch.float32)[None, None]
            a = F.interpolate(a, size=(SIDE, SIDE), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            a = ((a - mean) / std).to(dev)
            with torch.no_grad():
                tok = model.forward_features(a)["x_norm_patchtokens"][0]
            g = SIDE // 14
            np.save(f, tok.reshape(g, g, -1).cpu().numpy().astype(np.float16))
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
