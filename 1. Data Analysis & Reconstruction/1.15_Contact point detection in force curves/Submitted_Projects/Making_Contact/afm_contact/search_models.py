# Author: William W. Hyatt II

"""Build the networks used in the architecture search."""

import torch
from torch import nn

from . import rescnn


class GlobalContext(nn.Module):
    """Use attention to compare each part of the curve with the rest of the trace."""

    def __init__(self, width):
        """Set up the attention layer for the selected network width."""
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=3*width, dropout=0.08,
            activation="gelu", batch_first=True, norm_first=True,
        )

    def forward(self, x):
        """Apply attention across the curve and restore the original channel order."""
        return self.layer(x.transpose(1, 2)).transpose(1, 2)


def build_model(kind, width):
    """Build the residual CNN, attention model or temporal convolutional network."""
    if kind not in ("rescnn", "attention", "tcn"):
        raise ValueError(f"Unknown architecture {kind!r}")
    if kind == "attention" and width % 12:
        raise ValueError("Attention width must be a multiple of 12")
    model = rescnn.ContactNet(width)
    if kind == "attention":
        model.blocks.append(GlobalContext(width))
    elif kind == "tcn":
        for branch in model.branches:
            branch.stride = (1,)
            branch.padding = (branch.kernel_size[0] // 2,)
        model.blocks = nn.Sequential(*(
            rescnn.ResidualBlock(width, d) for d in (1, 2, 4, 8, 16, 32)
        ))
        model.head[-1] = nn.Conv1d(width, 1, 1)
    return model
