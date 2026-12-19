"""Training-only supervision of carbide area and its stability across acquisitions."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def area_loss(logits: torch.Tensor, targets: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Penalize field error and changes in local error between registered views.

    Args:
        logits: Binary logits [N, 2, H, W] with carbide in channel one.
        targets: Average-pooled carbide fractions [N, H, W] in [0, 1].
        groups: Long training field IDs [N] on the same device. Each repeated ID
            denotes distinct acquisitions of one tracing with shared geometry.
            Unique IDs give the supervised area control.

    Returns:
        A scalar to add to the mean segmentation loss. Each image contributes
        equally, averaging over its peers first. Singletons have no paired cost.

    Raises:
        ValueError: If the input shapes do not describe a nonempty binary batch.
    """
    if logits.ndim != 4 or logits.shape[1] != 2 or not logits.numel():
        raise ValueError("Expected nonempty logits [N, 2, H, W].")
    if targets.shape != logits[:, 1].shape or groups.shape != (len(logits),):
        raise ValueError("Expected targets [N, H, W] and groups [N] matching logits.")

    dtype = torch.promote_types(logits.dtype, torch.float32)
    error = logits.softmax(dim=1, dtype=dtype)[:, 1] - targets
    field = _penalty(error.mean(dim=(-2, -1)))

    # Pool before forming pairs so the comparison uses only four numbers per view.
    local = F.adaptive_avg_pool2d(error, (2, 2)).flatten(1)
    pair_cost = _penalty((local[:, None] - local[None, :]) / 2).mean(dim=-1)
    peers = groups[:, None] == groups[None, :]
    peers.fill_diagonal_(fill_value=False)
    paired = (pair_cost * peers).sum(dim=1) / peers.sum(dim=1).clamp_min(1)
    return (field + paired).mean()


def _penalty(error: torch.Tensor) -> torch.Tensor:
    """Smooth absolute errors at the challenge tolerance of five percentage points."""
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.05, reduction="none")
