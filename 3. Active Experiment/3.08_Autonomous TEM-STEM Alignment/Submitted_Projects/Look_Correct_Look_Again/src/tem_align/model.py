"""The aberration estimator: Ronchigram stack -> 10 aberration values.

Depends on torch and numpy only, so that a submission file can carry a copy.

Targets span three orders of magnitude (from the episode start down to residuals inside the
score tolerance, see scripts/oracle_tolerance.py). The network therefore predicts ``asinh(value / scale)``, with
``scale`` near each term's tolerance: errors are weighted relatively for large values and
absolutely for values near the tolerance.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

# Order of Aberrations.as_array(): c1, c3, a1x, a1y, b2x, b2y, a2x, a2y, a3x, a3y.
# Per-value scale in knob units, about the single-term tolerance for a full score.
TARGET_SCALE = np.array([1.0, 2.0, 1.0, 1.0, 15.0, 15.0, 40.0, 40.0, 2.0, 2.0], dtype=np.float32)
IMAGE_SCALE = 1.0  # Ronchigram intensities are of order 1 (0 outside the aperture, up to ~5)


def encode(values: torch.Tensor) -> torch.Tensor:
    """Aberration values (knob units) -> network target space."""
    return torch.asinh(values / values.new_tensor(TARGET_SCALE))


def decode(encoded: torch.Tensor) -> torch.Tensor:
    """Network output -> aberration values (knob units)."""
    return torch.sinh(encoded) * encoded.new_tensor(TARGET_SCALE)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
        )
        self.skip = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(cin, cout, 1, bias=False))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class RonchNet(nn.Module):
    """A small residual CNN. Coordinate channels and a flattened head keep position: an
    aberration's signature is where in the Ronchigram the distortion sits, which global
    average pooling would discard."""

    def __init__(
        self, frames: int = 5, width: int = 32, outputs: int = 10, size: int = 256, input_bin: int = 1
    ):
        """``size`` is the side the network works on. Frames that arrive ``input_bin`` times
        larger (the microscope's native frames, when the model was trained on binned data)
        are averaged down first; frames already of side ``size`` pass unchanged."""
        super().__init__()
        self.size, self.input_bin = size, input_bin
        if size % 64:
            raise ValueError("image size must be a multiple of 64")
        channels = [width, width * 2, width * 4, width * 8, width * 8, width * 8]
        blocks, cin = [], frames + 2
        for cout in channels:
            blocks.append(Block(cin, cout))
            cin = cout
        self.features = nn.Sequential(*blocks)
        side = size // 64
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(cin * side * side, 512), nn.GELU(), nn.Linear(512, outputs)
        )
        axis = torch.linspace(-1.0, 1.0, size)
        self.register_buffer("coords", torch.stack(torch.meshgrid(axis, axis, indexing="ij"))[None])

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """``frames``: (batch, n_frames, size, size) intensities. Returns encoded targets."""
        x = frames.float() / IMAGE_SCALE
        if x.shape[-1] == self.size * self.input_bin and self.input_bin > 1:
            x = nn.functional.avg_pool2d(x, self.input_bin)
        if x.shape[-1] != self.size:
            raise ValueError(f"expected frames of side {self.size} or {self.size * self.input_bin}")
        x = torch.cat([x, self.coords.expand(x.shape[0], -1, -1, -1)], dim=1)
        return self.head(self.features(x))

    @torch.no_grad()
    def predict(self, frames: torch.Tensor) -> torch.Tensor:
        """Aberration values in knob units."""
        return decode(self(frames))
