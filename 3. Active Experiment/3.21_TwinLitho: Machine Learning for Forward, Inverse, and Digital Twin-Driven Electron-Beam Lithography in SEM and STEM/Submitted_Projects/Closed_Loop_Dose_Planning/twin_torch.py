"""Differentiable PyTorch copy of the TwinLitho forward model (CPU).

Matches twinlitho.TwinLitho.forward / adjoint exactly (checked in test_twin_torch.py).
Scoring always uses the original numpy simulator; torch is only used for planning.
"""
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from twinlitho import Process, PRESETS, gaussian, TwinLitho, geometry, metrics  # noqa: F401
from dataclasses import replace

NOMINAL = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1)            # notebook "nominal"
PUBLIC_SHIFT = replace(NOMINAL, dx=4, dy=0, gain=0.87, core=1.35)     # notebook "process shift"
HIDDEN_SHIFT = replace(NOMINAL, dx=-1, dy=2, gain=0.82, core=1.45)    # fresh condition, not used in training
FRESH_A = replace(NOMINAL, dx=5, dy=-2, gain=0.90, core=1.25)         # final fresh evaluation, declared before it was run
FRESH_B = replace(NOMINAL, dx=0, dy=1, gain=0.80, core=1.50)


def shift(a, dx, dy):
    """out[y, x] = a[y - dy, x - dx], zeros outside (same as twinlitho.shift)."""
    H, W = a.shape[-2:]
    if abs(dx) >= W or abs(dy) >= H:
        return torch.zeros_like(a)
    pl, pr, pt, pb = max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)
    a = F.pad(a, (pl, pr, pt, pb))
    return a[..., pb:pb + H, pr:pr + W]


class TorchTwin:
    def __init__(self, process: Process):
        self.process = process
        self.core = torch.tensor(gaussian(process.core / process.pitch), dtype=torch.float32)
        self.halo = torch.tensor(gaussian(process.halo / process.pitch), dtype=torch.float32)

    @staticmethod
    def _sep(x, k):
        r = (len(k) - 1) // 2
        x = F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))
        return F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))

    def blur(self, a):
        f = self.process.fraction
        return (1 - f) * self._sep(a, self.core) + f * self._sep(a, self.halo)

    def forward(self, dose):          # dose: (B,1,H,W)
        p = self.process
        return p.gain * shift(self.blur(dose), p.dx, p.dy)

    def adjoint(self, signal):
        p = self.process
        return p.gain * self.blur(shift(signal, -p.dx, -p.dy))


def soft_pattern(exposure, k=20.0):
    return torch.sigmoid(k * (exposure - 1.0))


def fidelity_loss(exposure, target, dose, cap, k=20.0, w_mse=0.1, w_bce=0.5, w_dose=0.004):
    """Threshold-aware loss: soft IoU + BCE on the soft developed pattern, exposure MSE as a
    stabiliser, small dose penalty. All differentiable through the forward model."""
    p = soft_pattern(exposure, k)
    inter = (p * target).sum((1, 2, 3))
    union = (p + target - p * target).sum((1, 2, 3))
    iou = 1 - (inter + 1e-3) / (union + 1e-3)
    bce = F.binary_cross_entropy(p.clamp(1e-5, 1 - 1e-5), target, reduction='none').mean((1, 2, 3))
    mse = ((exposure - 1.4 * target) ** 2).mean((1, 2, 3))
    return (iou + w_bce * bce + w_mse * mse + w_dose * dose.mean((1, 2, 3)))


def to_t(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float32))[None, None]
