"""DINOv2 ViT-S/14 patch features (self-supervised pretrained backbone, no labels; Apache-2.0). Loaded from the local pinned clone
and the local checkpoint (no network). Input: 256 px image -> per-channel 0.5-99.5 % stretch -> bicubic resize to `size` (770 px
by default: 55 x 55 tokens, about 4.7 input px per token) -> ImageNet normalisation. Protocol config said 1022 px (73 x 73 tokens);
770 px is used for CPU time (27-29 s vs about 10 s per image, Phase 4 measurement); recorded as a documented deviation."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from ..segmentation.physical_runner import to_uint8

MODELS = Path.home() / "models" / "grainfuse"
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])


class Dino:
    def __init__(self, size=770, threads=6):
        import torch
        torch.set_num_threads(threads)
        sys.path.insert(0, str(MODELS / "src" / "dinov2"))
        import warnings
        warnings.filterwarnings("ignore", message="xFormers is not available")
        from dinov2.models import vision_transformer as vits
        self.torch = torch
        self.size = size
        self.net = vits.vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)
        sd = torch.load(MODELS / "weights" / "dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True)
        self.net.load_state_dict(sd, strict=True)
        self.net.eval()

    def prep(self, channels):
        """channels: list of 1 or 3 float images (256x256). One channel is repeated to RGB."""
        if len(channels) == 1:
            channels = channels * 3
        u = np.stack([to_uint8(c)[0] for c in channels], -1).astype(np.float32)
        u = cv2.resize(u, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        u = np.clip(u, 0, 255) / 255.0
        return ((u - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)

    def __call__(self, channels):
        x = self.torch.from_numpy(self.prep(channels))
        with self.torch.inference_mode():
            t = self.net.forward_features(x)["x_norm_patchtokens"][0].numpy()
        n = self.size // 14
        return t.reshape(n, n, -1)
