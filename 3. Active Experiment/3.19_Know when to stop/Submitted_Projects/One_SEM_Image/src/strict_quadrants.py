"""Replay a numerical control with the analytic derivative of four nonoverlapping means."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import fit
import numerics
import torch
from common import PAPER, dump, require, sha
from torch.nn import functional as F


def quadrant_means(x: torch.Tensor) -> torch.Tensor:
    """Preserve the exact forward values and supply the gradient of an explicit blocked mean.

    For even dimensions the four bins are disjoint. Each input has exactly one
    derivative, 4 / (H*W), with respect to its own output. Adaptive pooling's
    CUDA backward is disabled in strict mode even on this nonoverlapping case.
    """
    require(x.ndim == 3 and x.shape[1] % 2 == x.shape[2] % 2 == 0, "Even spatial sizes only")
    n, h, w = x.shape
    forward = F.adaptive_avg_pool2d(x.detach(), (2, 2))
    average = x.reshape(n, 2, h // 2, 2, w // 2).mean((2, 4))
    return forward + (average - average.detach())


def absolute(x: torch.Tensor) -> torch.Tensor:
    """Use the original foreground-area loss in units of fractions."""
    return F.smooth_l1_loss(x, torch.zeros_like(x), beta=0.05, reduction="none")


def strict_area(logits: torch.Tensor, targets: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Use the same field and group losses, with the disjoint four-bin Jacobian."""
    dtype = torch.promote_types(logits.dtype, torch.float32)
    error = logits.softmax(dim=1, dtype=dtype)[:, 1] - targets
    field = absolute(error.mean(dim=(-2, -1)))
    local = quadrant_means(error).flatten(1)
    pair_cost = absolute((local[:, None] - local[None, :]) / 2).mean(dim=-1)
    peers = groups[:, None] == groups[None, :]
    peers.fill_diagonal_(fill_value=False)
    paired = (pair_cost * peers).sum(dim=1) / peers.sum(dim=1).clamp_min(1)
    return (field + paired).mean()


def run(args: argparse.Namespace) -> None:
    """Apply this numerical intervention only inside one isolated experiment."""
    args.strict = True
    with patch.object(fit, "area_loss", strict_area):
        numerics.run(args)
    dump(
        args.out / "variant.json",
        {
            "jacobian": "exact derivative of the disjoint 2x2 adaptive means",
            "backward": sha(args.out / "backward.json"),
            "full": sha(args.out / "full.json") if args.train else None,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=PAPER / "weights")
    p.add_argument("--train", action="store_true")
    run(p.parse_args())
