"""v5: a self-supervised vision transformer encoder in v4's U-Net (V5_PLAN.md).

The SEM foundation model of Ahmed et al. (arXiv 2604.05960, a ViT-MAE with a mixture of
experts) has no public weights, so the closest public stand-in is used: DINOv2 ViT-B/14
(Oquab et al., TMLR 2024; self-supervised on 142M natural images; Apache-2.0),
  dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
Only the encoder changes relative to v4 arm C: the decoder is v4's DecoderBlock stack with
the same widths, fed a ViTDet-style simple feature pyramid built from transformer blocks
3, 6, 9 and 12 at strides 4, 8, 16 and 32, and the stride-2 skip comes from a new stem
conv (in v4 it is the ResNet's first conv, which is also newly initialised).

Input stays v2's 8 channels. The patch embedding's RGB filters are summed into one grey
filter, given to every view channel at half weight; the flag channels start at zero
(the same rule as v4's first conv). A crop of H x W pixels is resized to 14/16 of its
side so that the token grid is H/16 x W/16, the stride of ResNet's third stage.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from v4_encoders import GREY_MEAN, GREY_STD, DecoderBlock

DIM, DEPTH, HEADS, PATCH = 768, 12, 12, 14
TAPS = (2, 5, 8, 11)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(DIM, 3 * DIM)
        self.attn.proj = nn.Linear(DIM, DIM)
        self.ls1 = nn.Module()
        self.ls1.gamma = nn.Parameter(torch.ones(DIM))
        self.norm2 = nn.LayerNorm(DIM, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(DIM, 4 * DIM)
        self.mlp.fc2 = nn.Linear(4 * DIM, DIM)
        self.ls2 = nn.Module()
        self.ls2.gamma = nn.Parameter(torch.ones(DIM))

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).reshape(B, N, 3, HEADS, DIM // HEADS) \
            .permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, DIM)
        x = x + self.ls1.gamma * self.attn.proj(a)
        return x + self.ls2.gamma * self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


def conv_bn(i, o, k=1, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True))


class ViTUNet(nn.Module):
    def __init__(self, weights: str | None = None):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(8, DIM, PATCH, PATCH)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, DIM))
        self.blocks = nn.ModuleList([Block() for _ in range(DEPTH)])
        self.stem = conv_bn(8, 64, 7, 2)
        self.up4 = nn.Sequential(nn.ConvTranspose2d(DIM, 512, 2, 2), nn.BatchNorm2d(512),
                                 nn.ReLU(inplace=True), nn.ConvTranspose2d(512, 256, 2, 2),
                                 nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.up8 = nn.Sequential(nn.ConvTranspose2d(DIM, 512, 2, 2), nn.BatchNorm2d(512),
                                 nn.ReLU(inplace=True))
        self.p16 = conv_bn(DIM, 1024)
        self.p32 = conv_bn(DIM, 2048, 3, 2)
        self.dec = nn.ModuleList([DecoderBlock(2048, 1024, 256), DecoderBlock(256, 512, 128),
                                  DecoderBlock(128, 256, 64), DecoderBlock(64, 64, 32),
                                  DecoderBlock(32, 0, 16)])
        self.out = nn.Conv2d(16, 1, 1)
        if weights:
            self.load_encoder(weights)

    def load_encoder(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        for k in ("mask_token", "norm.weight", "norm.bias"):  # final norm unused (taps)
            sd.pop(k, None)
        rgb = sd.pop("patch_embed.proj.weight")  # (768, 3, 14, 14)
        if sd["pos_embed"].shape != self.pos_embed.shape:
            self.pos_embed = nn.Parameter(torch.zeros_like(sd["pos_embed"]))
        missing, unexpected = self.load_state_dict(sd, strict=False)
        enc_missing = [k for k in missing if k.startswith(("blocks.", "cls_token", "pos_embed"))]
        assert not enc_missing and not unexpected, (enc_missing[:5], unexpected[:5])
        with torch.no_grad():
            self.patch_embed.proj.weight.zero_()
            self.patch_embed.proj.weight[:, :4] = rgb.sum(1, keepdim=True) / 2

    def encoder_parameters(self):
        yield self.cls_token
        yield self.pos_embed
        yield from self.blocks.parameters()

    def new_parameters(self):
        for m in (self.patch_embed, self.stem, self.up4, self.up8, self.p16, self.p32,
                  self.dec, self.out):
            yield from m.parameters()

    def _pos(self, h, w):
        pos = self.pos_embed
        n = pos.shape[1] - 1
        s = int(math.sqrt(n))
        grid = pos[:, 1:].reshape(1, s, s, DIM).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False)
        return torch.cat([pos[:, :1], grid.flatten(2).transpose(1, 2)], 1)

    def forward(self, x, embed=False):
        H, W = x.shape[-2:]
        assert H % 32 == 0 and W % 32 == 0, (H, W)
        img = (x[:, :4] - GREY_MEAN) / GREY_STD * x[:, 4:]
        z = torch.cat([img, x[:, 4:]], 1)
        h, w = H // 16, W // 16
        t = self.patch_embed.proj(F.interpolate(z, size=(h * PATCH, w * PATCH),
                                                mode="bilinear", align_corners=False))
        t = t.flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(len(t), -1, -1), t], 1) + self._pos(h, w)
        feats = []
        for i, blk in enumerate(self.blocks):
            t = blk(t)
            if i in TAPS:
                feats.append(t[:, 1:].transpose(1, 2).reshape(len(t), DIM, h, w))
        x0 = self.stem(z)
        x1, x2, x3, x4 = self.up4(feats[0]), self.up8(feats[1]), self.p16(feats[2]), self.p32(feats[3])
        d = x4
        for blk, skip in zip(self.dec, (x3, x2, x1, x0, None)):
            d = blk(d, skip)
        logit = self.out(d)
        return (logit, x4.mean(dim=(2, 3))) if embed else logit
