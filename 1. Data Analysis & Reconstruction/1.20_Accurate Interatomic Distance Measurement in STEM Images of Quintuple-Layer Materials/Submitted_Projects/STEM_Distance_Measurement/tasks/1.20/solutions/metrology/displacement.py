"""Spatial moment residual on overlapping local patches, in squared pixels."""

import torch
import torch.nn.functional as F


def displacement(p, y):
    t = torch.arange(-7, 8, device=y.device, dtype=y.dtype)
    i, j = torch.meshgrid(t, t, indexing="ij")
    kernels = torch.stack([torch.ones_like(i), i, j])[:, None]

    def moments(a):
        sums = F.conv2d(a, kernels, stride=5)
        return sums[:, 1:] / sums[:, :1].clamp_min(20), sums[:, :1]

    pred, _ = moments(p)
    truth, mass = moments(y)
    w = (mass / 100).square()
    return ((pred - truth).square() * w).mean()
