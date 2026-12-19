"""Greyscale wrappers for the archived ALOE, DINOv2 and MicroNet U-Net architectures."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import segmentation_models_pytorch as smp
import torch
from common import PAPER, require, sha
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from pathlib import Path

sys.path.insert(0, str(PAPER / "vendor"))
from models.interpretable_aloe import AloeBcosSeg, load_aloe_encoder_weights
from models.interpretable_dinov2 import Dinov2Seg


class Measurement(nn.Module):
    """Predict two logits per pixel from a single greyscale SEM observation."""

    mean: Tensor
    std: Tensor

    def __init__(self, arch: str, initial: Path | None = None) -> None:
        """Build one architecture with its matching initial weights, if requested."""
        super().__init__()
        self.arch = arch
        self.net: nn.Module
        if arch == "aloe":
            self.net = AloeBcosSeg(n_classes=2, decoder_tap_blocks=(4, 8, 12))
            if initial:
                load_aloe_encoder_weights(self.net.encoder, initial)
        elif arch == "dino":
            self.net = Dinov2Seg(classes=2)
            if initial:
                state = load_file(initial, device="cpu")
                state.pop("head.weight", None)
                state.pop("head.bias", None)
                self.encoder().load_state_dict(state, strict=True)
        elif arch == "unet":
            self.net = smp.Unet(encoder_name="inceptionv4", encoder_weights=None, classes=2)
            if initial:
                self.encoder().load_state_dict(
                    torch.load(initial, map_location="cpu", weights_only=True), strict=True
                )
        else:
            raise ValueError(f"Unknown architecture: {arch}")
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

    def encoder(self) -> nn.Module:
        """Return just the pretrained parameters for the lower learning rate."""
        return self.net.get_submodule("encoder.vit" if self.arch == "dino" else "encoder")

    def forward(self, gray: Tensor) -> Tensor:
        """Expand unit-interval image intensities before the model-specific transform."""
        x = gray.expand(-1, 3, -1, -1)
        if self.arch == "dino":
            x = (x - self.mean) / self.std
        return self.net(x)


def initialise(arch: str, config: dict[str, Any], directory: Path) -> Measurement:
    """Load only the locally verified pretrained encoder."""
    source = config["initial"][arch]
    path = directory / source["file"]
    require(sha(path) == source["sha256"], f"Bad initial weights: {path.name}")
    return Measurement(arch, path)


def block_average(x: Tensor, size: int) -> Tensor:
    """Use the same non-overlapping averages for greyscale and binary target arrays."""
    require(
        x.ndim == 3 and x.shape[-2] == x.shape[-1] and size > 0 and x.shape[-1] % size == 0,
        "Invalid pooling",
    )
    return F.avg_pool2d(x[:, None].float(), x.shape[-1] // size).squeeze(1)
