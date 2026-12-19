# Author: William W. Hyatt II

"""Find the contact point using a multiscale residual CNN."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .contact_model import N_POINTS


def augment(force):
    """Vary the force, drift and noise while keeping the contact point fixed."""
    def uniform():
        """Pick a random value between zero and one for each curve."""
        return torch.rand((len(force), 1), device=force.device)

    ramp = torch.linspace(-0.5, 0.5, force.size(1), device=force.device)
    gain = 0.9 + 0.2 * uniform()
    drift = (uniform() - 0.5) * 0.6 * ramp
    noise = 0.075 * uniform() * torch.randn_like(force)
    spikes = (torch.rand_like(force) < 0.003) * torch.randn_like(force) * 0.25
    perturbed = force * gain + drift + noise + spikes
    return torch.where(uniform() < 0.75, perturbed, force)


class ResidualBlock(nn.Module):
    """Learn how to adjust the features at each point on the curve."""
    def __init__(self, width, dilation):
        """Set up the convolution layers for the specified width and dilation."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(width), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout1d(0.08),
            nn.Conv1d(width, width, 1, bias=False),
        )

    def forward(self, x):
        """Add the changes learned by the block back to its input."""
        return x + self.layers(x)


class ContactNet(nn.Module):
    """Look for contact over short and long sections of the same curve."""

    def __init__(self, width=24):
        """Set up filters that span 3, 9 and 21 samples."""
        super().__init__()
        if width < 3 or width % 3:
            raise ValueError("width must be a positive multiple of three")
        self.width = width
        self.register_buffer("position", torch.linspace(-1.5, 1.5, N_POINTS))
        kernel = torch.softmax(-0.5 * (torch.arange(-6, 7) / 2).square(), 0)
        self.register_buffer("kernel", kernel.view(1, 1, -1))
        self.branches = nn.ModuleList(
            nn.Conv1d(14, width // 3, k, stride=3, padding=(k-3)//2, bias=False)
            for k in (3, 9, 21)
        )
        self.blocks = nn.Sequential(*(ResidualBlock(width, d) for d in (1, 3, 8)))
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.SiLU(), nn.Conv1d(width, 3, 1))

    def channels(self, force):
        """Calculate the force, slope and curvature around each sample."""
        smooth = F.conv1d(F.pad(force[:, None], (6, 6), mode="replicate"), self.kernel)[:, 0]
        low = smooth.amin(dim=1, keepdim=True)
        scale = (smooth.amax(dim=1, keepdim=True) - low).clamp_min(1e-5)
        channels = [
            torch.asinh((force - low) * 3),
            torch.log1p((smooth - low) * 3),
            (smooth - low) / scale,
            self.position.expand_as(force),
        ]
        pad = F.pad(smooth, (24, 24), mode="replicate")
        for k in (1, 4, 12, 24):
            before = smooth - pad[:, 24-k:24-k+N_POINTS]
            after = pad[:, 24+k:24+k+N_POINTS] - smooth
            channels.extend([torch.asinh(before / (0.08*k)), torch.asinh(after / (0.08*k))])
            if k in (1, 4):
                channels.append(torch.asinh((after - before) / (0.012*k*k)))
        return torch.stack(channels, dim=1)

    def forward(self, force):
        """Combine the three filter outputs to score each of the 306 samples."""
        x = self.channels(force)
        context = self.blocks(torch.cat([branch(x) for branch in self.branches], dim=1))
        return self.head(context).transpose(1, 2).reshape(len(force), N_POINTS)


@torch.inference_mode()
def predict_cdf(model, force, batch_size=256):
    """Predict the cumulative probability of contact along each curve in batches."""
    if force.ndim != 2 or force.shape[1] != N_POINTS or not len(force):
        raise ValueError(f"Expected nonempty batches of {N_POINTS} samples")
    x = torch.as_tensor(force, device=model.position.device, dtype=torch.float32)
    logits = torch.cat([model(batch) for batch in x.split(batch_size)])
    result = logits.softmax(dim=1).cumsum(dim=1).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite CNN predictions")
    return result


def resolve_device(name):
    """Check that the requested CPU or GPU is available."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose cpu, cuda, cuda:N or auto")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Check the PyTorch build and GPU visibility.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"No visible GPU at {device}")
    return device


def scores(models, force):
    """Average the cumulative contact probabilities across the trained networks."""
    return np.mean([predict_cdf(m, force) for m in models], axis=0)
