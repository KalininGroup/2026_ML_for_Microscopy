"""Conditional diffusion: a small pixel-space U-Net draws several plausible fills.

The visible image and the mask condition every step; visible pixels always enter unnoised, only
the gap is noised. v-parametrization with a cosine schedule (alpha = cos(pi t / 2), sigma =
sin(pi t / 2)), DDIM sampling. All samples of one case run as one batch; randomness comes only
from x.seed. The prediction is the sample mean, std_raw the sample spread (ddof=1).

Fine-tuning trap: in the original gap M the true value is unknown and cannot be noised. There the
axes fill serves as a placeholder for the clean image, and M is excluded from the loss, which
uses the holdout H only. GroupNorm only; float32 by default, bfloat16 optional, never float16.
"""

import math
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from examples.pretrain_common import (
    FAMILIES,
    MaskedImageStream,
    challenge_sources,
    family_of,
    file_digest,
    holdout_loss,
    image_digests,
    recover_images,
    state_folder,
    train_networks,
)
from trustfill.api import Input, Prediction, TrainingExample
from trustfill.reference import axes

FORMAT = "diffusion-v1"
CHANNELS = (32, 64, 128, 128)
GROUP_NORM_GROUPS = 8
TIME_EMBEDDING = 128
DEFAULTS = {
    "steps": 2000,
    "batch_size": 16,
    "lr": 0.0001,
    "weight_decay": 0.0,
    "precision": "float32",
    "device": "cpu",
    "workers": 0,
    "log_every": 100,
    "checkpoint_every": 500,
    "samples": 8,
    "sampling_steps": 50,
}


def autocast_type(precision: str) -> torch.dtype | None:
    """Mixed precision type for a precision name.

    Args:
        precision: "float32" or "bfloat16".

    Returns:
        torch.bfloat16 or None for float32.
    """
    if precision not in ("float32", "bfloat16"):
        raise ValueError(f"precision {precision} not supported; use float32 or bfloat16")
    return torch.bfloat16 if precision == "bfloat16" else None


def schedule(time_fraction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine schedule.

    Args:
        time_fraction: diffusion time in [0, 1], any shape.

    Returns:
        (alpha, sigma) with alpha**2 + sigma**2 = 1, same shape.
    """
    return torch.cos(0.5 * math.pi * time_fraction), torch.sin(0.5 * math.pi * time_fraction)


class ResidualBlock(nn.Module):
    """Two GroupNorm-SiLU-convolutions with a time embedding added in between."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Build the block.

        Args:
            in_channels: input channels.
            out_channels: output channels.
        """
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(GROUP_NORM_GROUPS, in_channels), nn.SiLU(), nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.time = nn.Linear(TIME_EMBEDDING, out_channels)
        self.second = nn.Sequential(nn.GroupNorm(GROUP_NORM_GROUPS, out_channels), nn.SiLU(), nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, hidden: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            hidden: features, shape (batch, in_channels, height, width).
            embedding: time embedding, shape (batch, TIME_EMBEDDING).

        Returns:
            Features, shape (batch, out_channels, height, width).
        """
        output = self.first(hidden) + self.time(embedding)[:, :, None, None]
        return self.skip(hidden) + self.second(output)


class DenoisingUNet(nn.Module):
    """Small U-Net that predicts v from the noisy image, the visible image, the mask and the time."""

    def __init__(self, channels: tuple[int, ...] = CHANNELS) -> None:
        """Build the network.

        Args:
            channels: channels per resolution level; each further level halves the resolution.
        """
        super().__init__()
        self.channels = tuple(channels)
        self.time_mlp = nn.Sequential(nn.Linear(TIME_EMBEDDING, TIME_EMBEDDING), nn.SiLU(), nn.Linear(TIME_EMBEDDING, TIME_EMBEDDING))
        self.input = nn.Conv2d(3, channels[0], 3, padding=1)
        self.down_blocks, self.downsample = nn.ModuleList(), nn.ModuleList()
        previous = channels[0]
        for level, width in enumerate(channels):
            self.down_blocks.append(ResidualBlock(previous, width))
            if level < len(channels) - 1:
                self.downsample.append(nn.Conv2d(width, width, 3, stride=2, padding=1))
            previous = width
        self.middle = nn.ModuleList([ResidualBlock(previous, previous), ResidualBlock(previous, previous)])
        self.up_blocks, self.upsample = nn.ModuleList(), nn.ModuleList()
        for level in reversed(range(len(channels))):
            self.up_blocks.append(ResidualBlock(previous + channels[level], channels[level]))
            previous = channels[level]
            if level > 0:
                self.upsample.append(nn.Conv2d(previous, previous, 3, padding=1))
        self.output = nn.Sequential(nn.GroupNorm(GROUP_NORM_GROUPS, previous), nn.SiLU(), nn.Conv2d(previous, 1, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    @property
    def multiple(self) -> int:
        """Image sides must be divisible by this number.

        Returns:
            2 ** (levels - 1).
        """
        return 2 ** (len(self.channels) - 1)

    def forward(self, inputs: torch.Tensor, time_fraction: torch.Tensor) -> torch.Tensor:
        """Predict v.

        Args:
            inputs: noisy image, visible image (zero in the gap) and mask, shape (batch, 3, height, width).
            time_fraction: diffusion time in [0, 1], shape (batch,).

        Returns:
            v prediction, shape (batch, height, width).
        """
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(TIME_EMBEDDING // 2, device=inputs.device) / (TIME_EMBEDDING // 2))
        angles = 1000.0 * time_fraction.float()[:, None] * frequencies[None, :]
        embedding = self.time_mlp(torch.cat([torch.sin(angles), torch.cos(angles)], dim=1))
        hidden, skips = self.input(inputs), []
        for level, block in enumerate(self.down_blocks):
            hidden = block(hidden, embedding)
            skips.append(hidden)
            if level < len(self.downsample):
                hidden = self.downsample[level](hidden)
        for block in self.middle:
            hidden = block(hidden, embedding)
        for index, block in enumerate(self.up_blocks):
            hidden = block(torch.cat([hidden, skips.pop()], dim=1), embedding)
            if index < len(self.upsample):
                hidden = self.upsample[index](nn.functional.interpolate(hidden, scale_factor=2.0, mode="nearest"))
        return self.output(hidden)[:, 0, :, :]


def features(image: np.ndarray, mask: np.ndarray, mask_kind: str) -> np.ndarray:
    """Condition and placeholder from the visible pixels of one normalized image.

    Args:
        image: normalized image, NaN where mask is True, shape (height, width).
        mask: True for missing pixels, shape (height, width).
        mask_kind: task type for the axes fill.

    Returns:
        Visible image with zeros in the gap, mask and axes fill, shape (3, height, width).
    """
    fill = axes(Input(image, mask, "", mask_kind, {}, 0)).mean
    return np.stack((np.where(mask, 0.0, image), mask, fill)).astype(np.float32)


def compute_loss(network: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """v-prediction loss on the holdout H only; the original gap M is noised from the axes fill.

    Args:
        network: denoising U-Net.
        batch: "inputs" (batch, 3, height, width) from features, "target" and "holdout" (batch, height, width).

    Returns:
        Scalar loss.
    """
    condition, mask, fill = batch["inputs"][:, 0, :, :], batch["inputs"][:, 1, :, :] > 0.5, batch["inputs"][:, 2, :, :]
    holdout = batch["holdout"]
    clean = torch.where(holdout, batch["target"], torch.where(mask, fill, condition))
    time_fraction = torch.rand(clean.shape[0], device=clean.device)
    alpha, sigma = schedule(time_fraction[:, None, None])
    noise = torch.randn_like(clean)
    noisy = torch.where(mask, alpha * clean + sigma * noise, clean)
    prediction = network(torch.stack([noisy, condition, mask.float()], dim=1), time_fraction)
    return holdout_loss(prediction, {"target": alpha * noise - sigma * clean, "holdout": holdout})


@torch.no_grad()
def sample(
    network: nn.Module,
    condition: torch.Tensor,
    mask: torch.Tensor,
    noise: torch.Tensor,
    steps: int,
    autocast_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Deterministic DDIM sampling of all samples of one case as one batch.

    Args:
        network: denoising U-Net in eval mode.
        condition: visible image with zeros in the gap, shape (height, width).
        mask: True for missing pixels, shape (height, width).
        noise: starting noise, shape (samples, height, width).
        steps: DDIM steps from t = 1 to t = 0.
        autocast_dtype: mixed precision type or None.

    Returns:
        Samples in normalized units, visible pixels exact, shape (samples, height, width).
    """
    count = noise.shape[0]
    condition, mask = condition.expand(count, -1, -1), mask.expand(count, -1, -1)
    current = torch.where(mask, noise, condition)
    times = torch.linspace(1.0, 0.0, steps + 1, device=noise.device)
    for step in range(steps):
        alpha, sigma = schedule(times[step])
        alpha_next, sigma_next = schedule(times[step + 1])
        inputs = torch.stack([current, condition, mask.float()], dim=1)
        with torch.autocast(noise.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            velocity = network(inputs, times[step].expand(count)).float()
        clean = alpha * current - sigma * velocity
        noise_estimate = sigma * current + alpha * velocity
        current = torch.where(mask, alpha_next * clean + sigma_next * noise_estimate, condition)
    return current


def load_networks(checkpoint: str | Path | None, device: torch.device, channels: tuple[int, ...] = CHANNELS) -> dict[str, DenoisingUNet]:
    """Create both networks, optionally from a checkpoint that also fixes the channels.

    Args:
        checkpoint: file written by save_networks, or None for a fresh start.
        device: target device.
        channels: channels per level for a fresh start.

    Returns:
        Network per family.
    """
    state = None
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            raise ValueError(f"{checkpoint}: expected {FORMAT} checkpoint")
        channels = tuple(state["channels"])
    networks = {family: DenoisingUNet(channels) for family in FAMILIES}
    if state is not None:
        for family, network in networks.items():
            network.load_state_dict(state["networks"][family], strict=True)
    return {family: network.to(device) for family, network in networks.items()}


def save_networks(networks: dict[str, DenoisingUNet], path: str | Path, metadata: dict) -> None:
    """Write both networks, their channels and plain metadata to one file.

    Args:
        networks: network per family.
        path: destination.
        metadata: JSON-like metadata such as the training log.
    """
    torch.save(
        {
            "format": FORMAT,
            "channels": list(next(iter(networks.values())).channels),
            "networks": {family: network.state_dict() for family, network in networks.items()},
            "metadata": metadata,
        },
        path,
    )


def train(examples: Iterable[TrainingExample], config: dict, seed: int, destination: Path) -> None:
    """Fine-tune on Challenge Train: rebuild the images, draw fresh masks, train both families.

    Args:
        examples: training examples of the current rotation.
        config: method params, see DEFAULTS; "checkpoint" is the starting point.
        seed: training seed from the runner.
        destination: checkpoint file to write.
    """
    config = {**DEFAULTS, **config}
    autocast_type(config["precision"])
    torch.manual_seed(seed)
    images = recover_images(examples)
    device = torch.device(config["device"])
    networks = load_networks(config.get("checkpoint"), device)
    streams = {}
    for family in FAMILIES:
        sources = challenge_sources(images, family)
        if sources:
            streams[family] = MaskedImageStream(sources, features, config["batch_size"], seed)
    identity = {
        "images": image_digests(images),
        "seed": seed,
        "config": {key: value for key, value in config.items() if key != "checkpoint"},
        "checkpoint": file_digest(config["checkpoint"]) if "checkpoint" in config else None,
    }
    log = train_networks(networks, streams, compute_loss, config, state_folder("diffusion", identity))
    save_networks(networks, destination, {"log": log, "families": sorted(streams), "images": len(identity["images"])})


def build(config: dict) -> Callable[[Input], Prediction]:
    """Load the checkpoint once per rotation and return the sampler.

    Args:
        config: method params with the resolved "checkpoint", "samples" and "sampling_steps".

    Returns:
        Function from Input to Prediction with mean and std_raw in original units.
    """
    config = {**DEFAULTS, **config}
    device = torch.device(config["device"])
    autocast_dtype = autocast_type(config["precision"]) if device.type == "cuda" else None
    networks = {family: network.eval() for family, network in load_networks(config.get("checkpoint"), device).items()}

    def predict(x: Input) -> Prediction:
        start = time.perf_counter()
        family = family_of(x.dataset)
        network = networks[family]
        visible = x.image[~x.mask].astype(np.float64)
        center, scale = visible.mean(), visible.std() or 1.0
        height, width = x.image.shape
        padding = ((0, -height % network.multiple), (0, -width % network.multiple))
        condition = np.pad(np.where(x.mask, 0.0, (x.image - center) / scale), padding, mode="reflect")
        mask = np.pad(x.mask, padding, mode="reflect")
        noise = np.random.default_rng(x.seed).standard_normal((config["samples"], *condition.shape))
        samples = sample(
            network,
            torch.as_tensor(condition, dtype=torch.float32, device=device),
            torch.as_tensor(mask, device=device),
            torch.as_tensor(noise, dtype=torch.float32, device=device),
            config["sampling_steps"],
            autocast_dtype,
        )
        samples = samples[:, :height, :width].double().cpu().numpy() * scale + center
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return Prediction(
            samples.mean(axis=0),
            std_raw=samples.std(axis=0, ddof=1),
            metadata={"family": family, "samples": config["samples"], "sampling_steps": config["sampling_steps"],
                      "seconds": time.perf_counter() - start, "device": str(device)},
        )

    return predict
