"""DINOv2 segmenter of the hackathon run (run_dinov2_only.py), rebuilt so it runs offline from this folder.

Model: frozen DINOv2 ViT-S/14 backbone (Meta, pretrained weights in model/dinov2_vits14_pretrain.pth)
+ a trained 1x1 convolution head (384 DINOv2 features + 4 view flags -> carbide probability).
One head per fold in model/heads/<specimen>/; each was trained on the other two specimens, so a region is
always predicted by the head that never saw its specimen. The model sees one view (image) at a time.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent / "model"
VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]  # order of the 4 view flags
PATCH = 112        # images are predicted in 112 x 112 patches (divisible by the DINOv2 patch size 14)
STRIDE = 56        # patches overlap by half; overlapping predictions are averaged
INFER_BATCH = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone():
    """DINOv2 ViT-S/14 from the code and weights in model/ (no internet needed)."""
    sys.path.insert(0, str(MODEL_DIR / "dinov2_code"))
    from dinov2.hub.backbones import dinov2_vits14
    backbone = dinov2_vits14(pretrained=False)
    backbone.load_state_dict(torch.load(MODEL_DIR / "dinov2_vits14_pretrain.pth", map_location="cpu"))
    return backbone.to(DEVICE).eval().requires_grad_(False)


class DinoSegmenter(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = backbone
        self.head = nn.Conv2d(384 + 4, 1, 1)
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x):
        # x: (batch, 5, h, w) = grey image in [0, 1] + 4 view flags
        h, w = x.shape[-2:]
        rgb = (x[:, :1].repeat(1, 3, 1, 1) - self.rgb_mean) / self.rgb_std
        with torch.no_grad():
            z = self.encoder.forward_features(rgb)["x_norm_patchtokens"]
        z = z.transpose(1, 2).reshape(len(x), 384, h // 14, w // 14)
        flags = x[:, 1:, 0:1, 0:1].expand(-1, -1, h // 14, w // 14)
        logits = self.head(torch.cat([z, flags], 1))
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False).sigmoid()


def load_model(specimen, backbone):
    """Segmenter with the head that was trained without `specimen`."""
    model = DinoSegmenter(backbone)
    model.head.load_state_dict(torch.load(MODEL_DIR / "heads" / specimen / "weights.pth", map_location="cpu"))
    return model.to(DEVICE).eval()


def _input_tensor(image, view):
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None]
    flags = torch.zeros(4, *x.shape[-2:])
    flags[VIEWS.index(view)] = 1
    return torch.cat([x, flags], 0)


def _starts(n):
    return sorted(set(list(range(0, n - PATCH + 1, STRIDE)) + [n - PATCH]))


@torch.inference_mode()
def predict(model, image, view):
    """Carbide probability map (same size as the uint8 image) for one view."""
    h, w = image.shape
    x = np.pad(image.astype(np.float32) / 255., ((0, max(0, PATCH - h)), (0, max(0, PATCH - w))), mode="edge")
    coords = [(i, j) for i in _starts(x.shape[0]) for j in _starts(x.shape[1])]
    total = np.zeros(x.shape, np.float32)
    count = np.zeros_like(total)
    for k in range(0, len(coords), INFER_BATCH):
        batch = coords[k:k + INFER_BATCH]
        inp = torch.stack([_input_tensor(x[i:i + PATCH, j:j + PATCH], view) for i, j in batch]).to(DEVICE)
        for (i, j), p in zip(batch, model(inp)[:, 0].cpu().numpy()):
            total[i:i + PATCH, j:j + PATCH] += p
            count[i:i + PATCH, j:j + PATCH] += 1
    return (total / count)[:h, :w].copy()
