"""U-Net, loss and learning-rate schedule (as in the nanowire training script)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .common import CARBIDE, IGNORE, warmup_steps


def build_model(encoder: str = "resnet34", weights: str | None = "imagenet") -> torch.nn.Module:
    """smp U-Net, one grey input channel, one output logit. With in_channels=1 smp folds
    the ImageNet first-layer RGB filters into one channel."""
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=1, classes=1)


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """BCE + soft Dice, equal weight, both over non-ignored pixels only.

    BCE is the mean over valid pixels; Dice is one batch Dice with +1 smoothing.
    Unchanged from the nanowire script apart from dropping skeleton recall.
    """
    logits = logits.float()
    valid = (y != IGNORE).float()
    t = (y == CARBIDE).float()
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits)
    pv = p * valid
    dice = 1 - (2 * (pv * t).sum() + 1) / (pv.sum() + (t * valid).sum() + 1)
    return bce + dice, {"bce": bce.detach(), "dice": dice.detach()}


def lr_factor(step: int, steps: int) -> float:
    """Multiplier of the base lr at optimiser step `step` (0-based): linear warm-up
    times a cosine that starts at step 0 and reaches zero at `steps` (nanowire)."""
    warm = warmup_steps(steps)
    return min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(step, steps) / steps))
