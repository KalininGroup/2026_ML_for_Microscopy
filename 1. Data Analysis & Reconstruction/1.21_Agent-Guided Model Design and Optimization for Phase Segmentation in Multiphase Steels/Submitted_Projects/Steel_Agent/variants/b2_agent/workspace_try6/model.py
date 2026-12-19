"""Variant contract (same for every variant):
  build_model(cfg) -> nn.Module          REQUIRED. Input (N,1,512,512) in [0,1], output logits (N,2,H,W).
  build_loss(cfg) -> fn(logits, target)  optional. Default: CE + Dice, ignore 255.
  train_transform(img, mask)             optional. Default: random flips + 90 deg rotations.
  build_optimizer(cfg, params)           optional. Default: AdamW(lr, weight_decay) + cosine schedule.

This variant: B0 network and training plus D4 test-time augmentation at inference (unchanged),
with concurrent spatial and channel squeeze-and-excitation (scSE) attention in every
U-Net decoder block, selected by the config key `decoder_attention` (scse; smp default reduction 16).
Motivation: Roy et al., "Concurrent Spatial and Channel Squeeze & Excitation in Fully Convolutional
Networks", DOI 10.1007/978-3-030-00928-1_48.
In eval mode the model averages softmax probabilities over the 8 symmetries of the square
(4 rotations x horizontal flip) and returns log of the mean probability as logits.

The one change in this try: a custom train_transform. It reproduces the default augmentation
(horizontal flip p=0.5, vertical flip p=0.5, rot90 by k uniform in {0,1,2,3}) and then, with
probability 0.5, applies a random affine warp: rotation angle uniform in [0, 2*pi), isotropic zoom
log-uniform in [0.75, 1.333], no translation, no shear, reflection padding. The image is resampled
bilinearly and the mask with nearest neighbour, so labels stay in {0, 1, 255}.
Motivation: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation",
DOI 10.1007/978-3-319-24574-4_28 (strong geometric augmentation for small segmentation data sets);
Shorten and Khoshgoftaar, "A survey on Image Data Augmentation for Deep Learning",
DOI 10.1186/s40537-019-0197-0.
All random numbers come from the torch RNG (torch.rand / torch.randint), so DataLoader workers get
distinct random streams that vary per epoch. No transform is applied at validation.
Loss and optimizer are the trainer defaults (as in B0)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


AFFINE_P = 0.5       # probability of applying the affine warp after the default flips/rot90
ZOOM_MIN = 0.75      # zoom is log-uniform in [ZOOM_MIN, ZOOM_MAX]
ZOOM_MAX = 1.333


class D4TTA(nn.Module):
    """Wraps a segmentation net. Training: plain forward. Eval: D4 test-time augmentation."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        if self.training:
            return self.net(x)

        p_sum = None
        for k in (0, 1, 2, 3):
            for flip in (False, True):
                xt = torch.rot90(x, k, dims=(2, 3))
                if flip:
                    xt = torch.flip(xt, dims=(3,))
                y = self.net(xt)
                # invert in reverse order: undo flip first, then undo rotation
                if flip:
                    y = torch.flip(y, dims=(3,))
                y = torch.rot90(y, -k, dims=(2, 3))
                p = torch.softmax(y.float(), dim=1)
                p_sum = p if p_sum is None else p_sum + p

        p_mean = p_sum / 8.0
        return torch.log(p_mean.clamp_min(1e-7))


def build_model(cfg):
    kwargs = dict(
        encoder_name=cfg.get("encoder", "resnet34"),
        encoder_weights="imagenet" if cfg.get("pretrained", True) else None,
        in_channels=1,
        classes=2,
    )
    decoder_attention = cfg.get("decoder_attention", None)
    if decoder_attention is not None:
        # scSE attention in each decoder block of smp.Unet
        kwargs["decoder_attention_type"] = decoder_attention
    net = getattr(smp, cfg.get("arch", "Unet"))(**kwargs)
    return D4TTA(net)


def train_transform(img, mask):
    """img: HxW float32 in [0,1]; mask: HxW int64 with values in {0, 1, 255}.
    Returns contiguous (img float32 HxW, mask int64 HxW)."""
    img = np.asarray(img, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.int64)

    # Step 1: default augmentation (random flips + 90 degree rotations), same for img and mask.
    if float(torch.rand(1)) < 0.5:
        img = img[:, ::-1]
        mask = mask[:, ::-1]
    if float(torch.rand(1)) < 0.5:
        img = img[::-1, :]
        mask = mask[::-1, :]
    k = int(torch.randint(0, 4, (1,)))
    if k:
        img = np.rot90(img, k)
        mask = np.rot90(mask, k)
    img = np.ascontiguousarray(img, dtype=np.float32)
    mask = np.ascontiguousarray(mask, dtype=np.int64)

    # Step 2: with probability AFFINE_P, random rotation + isotropic zoom with reflection padding.
    if float(torch.rand(1)) < AFFINE_P:
        h, w = img.shape
        theta = 2.0 * math.pi * float(torch.rand(1))
        lo = math.log(ZOOM_MIN)
        hi = math.log(ZOOM_MAX)
        z = math.exp(lo + (hi - lo) * float(torch.rand(1)))
        c = math.cos(theta) / z
        s = math.sin(theta) / z
        A = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=torch.float32)

        with torch.no_grad():
            grid = F.affine_grid(A[None], size=(1, 1, h, w), align_corners=False)
            img_t = torch.from_numpy(img)[None, None]
            mask_t = torch.from_numpy(mask.astype(np.float32))[None, None]
            img_w = F.grid_sample(img_t, grid, mode='bilinear', padding_mode='reflection',
                                  align_corners=False)
            mask_w = F.grid_sample(mask_t, grid, mode='nearest', padding_mode='reflection',
                                   align_corners=False)
            img = img_w[0, 0].clamp(0.0, 1.0).numpy().astype(np.float32)
            mask = torch.round(mask_w[0, 0]).numpy().astype(np.int64)

    img = np.ascontiguousarray(img, dtype=np.float32)
    mask = np.ascontiguousarray(mask, dtype=np.int64)
    return img, mask
