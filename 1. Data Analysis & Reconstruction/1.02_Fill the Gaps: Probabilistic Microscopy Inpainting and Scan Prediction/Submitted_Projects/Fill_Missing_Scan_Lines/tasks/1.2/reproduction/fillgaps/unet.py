"""Mask-aware residual U-Net trained from scratch on the train split only (organizer images +
organizer masks).  It refines the bridge2d fill and predicts a per-pixel Gaussian log-std.

Input channels : bridge2d fill (normalised by measured mean/std), mask, bridge2d raw std (normalised)
Output         : residual mean and log-scale in normalised units; measured pixels are copied through.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import recon

SQRT2 = 2 ** 0.5


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, cin=3, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(cin if i == 0 else ch[i - 1], ch[i]) for i in range(depth + 1)])
        self.up = nn.ModuleList([nn.Conv2d(ch[i + 1], ch[i], 1) for i in range(depth)])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in range(depth)])
        self.head = nn.Conv2d(ch[0], 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.dec))):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


def featurize(obs, mask, fill="bridge2d"):
    """numpy -> (features (3,H,W) float32, fill, raw_std, mu, sd).  `fill` names the classical
    reconstruction the network refines: "bridge2d" or "structured" (bridge2d + edge-following rows)."""
    fill, raw = (recon.structured if fill == "structured" else recon.bridge2d)(obs, mask)
    meas = fill[~mask]
    mu, sd = float(meas.mean()), float(meas.std()) or 1.0
    x = np.stack([(fill - mu) / sd, mask.astype(np.float64), np.minimum(raw / sd, 10.0)]).astype(np.float32)
    return x, fill, raw, mu, sd


def pad16(x):
    H, W = x.shape[-2:]
    ph, pw = (-H) % 16, (-W) % 16
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), H, W


class Reconstructor:
    """Callable (obs, mask) -> (recon, raw_std) around a trained checkpoint."""

    def __init__(self, ckpt, device=None):
        # CPU by default: single-threaded CPU inference gives the same numbers on every run and
        # machine class; set FILLGAPS_DEVICE=cuda for speed (results then agree to ~1e-4 dB).
        self.device = device or os.environ.get("FILLGAPS_DEVICE", "cpu")
        if self.device == "cpu":
            torch.set_num_threads(int(os.environ.get("FILLGAPS_TORCH_THREADS", "1")))
        sd = torch.load(ckpt, map_location="cpu")
        self.net = UNet(**sd["arch"]).to(self.device).eval()
        self.net.load_state_dict(sd["model"])
        self.ckpt = str(ckpt)
        self.fill = sd.get("fill", "bridge2d")

    @torch.no_grad()
    def __call__(self, obs, mask):
        x, fill, raw, mu, sd = featurize(obs, mask, self.fill)
        t, H, W = pad16(torch.from_numpy(x)[None].to(self.device))
        out = self.net(t)[0, :, :H, :W].double().cpu().numpy()
        rec = fill + out[0] * sd
        std = np.exp(np.clip(out[1], -12, 6)) * sd
        return recon.finish(rec, np.where(mask, 0.0, obs), mask), np.where(mask, std, 0.0)


def default_ckpt():
    return Path(__file__).resolve().parents[1] / "models" / "unet.pt"
