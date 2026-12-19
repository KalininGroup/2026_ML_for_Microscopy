"""U-Net with GroupNorm, loss, model file names and loading.

The architecture must stay identical to the one used for the saved .pt files,
otherwise load_state_dict will fail.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


def gblock(i, o, groups=C.GN_GROUPS):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(groups, o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(groups, o), nn.ReLU(inplace=True),
    )


class UNetGN(nn.Module):
    """4-level U-Net, 1 input channel, 1 output channel (carbide logits)."""

    def __init__(self, c=C.BASE_CHANNELS):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = gblock(1, c), gblock(c, 2 * c), gblock(2 * c, 4 * c), gblock(4 * c, 8 * c)
        self.b = gblock(8 * c, 16 * c)
        self.u4, self.d4 = nn.ConvTranspose2d(16 * c, 8 * c, 2, 2), gblock(16 * c, 8 * c)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), gblock(8 * c, 4 * c)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), gblock(4 * c, 2 * c)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), gblock(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        b = self.b(F.max_pool2d(e4, 2))
        d4 = self.d4(torch.cat([self.u4(b), e4], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)  # logits


def loss_fn(logits, y):
    """Binary cross-entropy + (1 - soft Dice), Dice smoothed by +1."""
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice


def model_path(folder, modality, held_out, seed):
    """e.g. unetgn_test_AsCast_seed0.pt (BSE) or unetgn_SE_test_AsCast_seed0.pt (SE)."""
    return Path(folder) / f"{C.MODEL_PREFIX[modality]}_{held_out}_seed{seed}.pt"


def load_model(path, device):
    m = UNetGN().to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.eval()


def load_ensemble(folder, modality, held_out, device, n=C.N_MEMBERS):
    """Load seeds 0..n-1 for one fold. Raises FileNotFoundError if any is missing."""
    return [load_model(model_path(folder, modality, held_out, k), device) for k in range(n)]


def count_models(folder):
    files = sorted(p.name for p in Path(folder).glob("*.pt"))
    return {
        "BSE": sum(f.startswith(C.MODEL_PREFIX["BSE"] + "_") for f in files),
        "SE": sum(f.startswith(C.MODEL_PREFIX["SE"] + "_") for f in files),
    }
