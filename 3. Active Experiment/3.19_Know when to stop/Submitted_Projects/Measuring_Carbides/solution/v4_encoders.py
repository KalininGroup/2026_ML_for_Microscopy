"""v4: v2's U-Net with a microscopy-pretrained ResNet-50 encoder, plus a shift pack.

Post-hoc (designed after v1-v3 held-out results); the arms and the rule that picks one
were written down before any v4 run (V4_PLAN.md).

Encoder weights: MicroNet ResNet-50 (Stuckner, Harder & Smith, npj Comput Mater 2022),
from NASA's pretrained-microscopy-models, MIT licence:
  huggingface.co/jstuckner/microscopy-resnet50-micronet           (MicroNet, v1.1)
  huggingface.co/jstuckner/microscopy-resnet50-imagenet-micronet  (ImageNet -> MicroNet)
The ResNet-50 below uses torchvision's layer names, so those state dicts load directly.

Input stays v2's 8 channels (4 views + 4 "acquired" flags). The pretrained first conv
sees grey images: its RGB filters are summed into one grey filter, given to every view
channel at half weight (about 2.5 views are present on average in training); the flag
channels start at zero. Views are standardised with ImageNet grey statistics and absent
views stay at zero.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GREY_MEAN, GREY_STD = 0.449, 0.226


class Bottleneck(nn.Module):
    def __init__(self, cin, width, stride=1):
        super().__init__()
        cout = width * 4
        self.conv1 = nn.Conv2d(cin, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, cout, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                            nn.BatchNorm2d(cout))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        return F.relu(self.bn3(self.conv3(x)) + idt, inplace=True)


def layer(cin, width, n, stride):
    blocks = [Bottleneck(cin, width, stride)] + [Bottleneck(width * 4, width) for _ in range(n - 1)]
    return nn.Sequential(*blocks)


class DecoderBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x if skip is None else torch.cat([x, skip], 1))


class PretrainedUNet(nn.Module):
    """ResNet-50 encoder (torchvision layout) + U-Net decoder (256, 128, 64, 32, 16)."""

    def __init__(self, weights: str | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(8, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = layer(64, 64, 3, 1)
        self.layer2 = layer(256, 128, 4, 2)
        self.layer3 = layer(512, 256, 6, 2)
        self.layer4 = layer(1024, 512, 3, 2)
        self.dec = nn.ModuleList([DecoderBlock(2048, 1024, 256), DecoderBlock(256, 512, 128),
                                  DecoderBlock(128, 256, 64), DecoderBlock(64, 64, 32),
                                  DecoderBlock(32, 0, 16)])
        self.out = nn.Conv2d(16, 1, 1)
        if weights:
            self.load_encoder(weights)

    def load_encoder(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        sd = {k.removeprefix("module.").removeprefix("encoder."): v for k, v in sd.items()}
        rgb = sd.pop("conv1.weight")  # (64, 3, 7, 7)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        enc_missing = [k for k in missing if not k.startswith(("dec.", "out.", "conv1."))]
        assert not enc_missing and not unexpected, (enc_missing[:5], unexpected[:5])
        with torch.no_grad():
            self.conv1.weight.zero_()
            self.conv1.weight[:, :4] = rgb.sum(1, keepdim=True) / 2

    def encoder_parameters(self):
        for m in (self.bn1, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def new_parameters(self):
        for m in (self.conv1, self.dec, self.out):
            yield from m.parameters()

    def forward(self, x, embed=False):
        img = (x[:, :4] - GREY_MEAN) / GREY_STD * x[:, 4:]
        x0 = F.relu(self.bn1(self.conv1(torch.cat([img, x[:, 4:]], 1))), inplace=True)
        x1 = self.layer1(F.max_pool2d(x0, 3, 2, 1))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        d = x4
        for blk, skip in zip(self.dec, (x3, x2, x1, x0, None)):
            d = blk(d, skip)
        logit = self.out(d)
        return (logit, x4.mean(dim=(2, 3))) if embed else logit


# ------------------------------------------------------------- shift pack ----


def randconv(x, rng, p=0.5):
    """RandConv (Xu et al., ICLR 2021) on each present view channel, in place.

    With probability p per sample: one random k x k filter (k in 1, 3, 5, 7) per view,
    output rescaled to the view's mean and SD, blended with the original at a ~ U(0, 1).
    Imitates spatially varying contrast/texture changes (etch relief, other matrices).
    """
    if rng.random() >= p:
        return x
    from scipy.ndimage import convolve
    for i in range(4):
        if x[4 + i, 0, 0] == 0:
            continue
        k = int(rng.choice([1, 3, 5, 7]))
        w = rng.normal(0, 1 / k, (k, k))
        c = convolve(x[i], w, mode="reflect")
        c = (c - c.mean()) / (c.std() + 1e-6) * x[i].std() + x[i].mean()
        a = rng.uniform()
        x[i] = a * x[i] + (1 - a) * c
    return x


def scale_window(h, w, crop, rng, lo=0.5, hi=2.0):
    """Side of a square window to cut and resize to `crop`: log-uniform scale in
    [lo, hi], capped by the region size. Spans part of the 5.4x ratio between the
    starter's Detail (3250x) and Overview (600x) magnifications."""
    s = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return int(min(round(crop * s), h, w))


def resize_to(x, y, crop):
    """x (8, S, S) -> (8, crop, crop) bilinear; y (S, S) -> nearest."""
    if x.shape[1] == crop:
        return x, y
    xt = torch.from_numpy(np.ascontiguousarray(x))[None]
    xt = F.interpolate(xt, size=(crop, crop), mode="bilinear", align_corners=False,
                       antialias=x.shape[1] > crop)
    yt = torch.from_numpy(np.ascontiguousarray(y))[None, None]
    yt = F.interpolate(yt, size=(crop, crop), mode="nearest")
    return xt[0].numpy(), yt[0, 0].numpy()
