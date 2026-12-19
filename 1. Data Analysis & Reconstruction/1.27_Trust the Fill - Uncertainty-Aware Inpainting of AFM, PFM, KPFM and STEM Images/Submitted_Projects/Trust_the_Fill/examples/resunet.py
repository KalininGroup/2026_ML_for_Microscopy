"""Residual U-Net: axes interpolation plus a learned correction.

One network for the scanning probe channels and one for STEM share a checkpoint file. Inputs are
the axes fill, the mask and the distance to the nearest visible pixel, all built per case from
visible pixels. The last layer starts at zero, so an untrained network returns the axes fill.

No computation depends on the batch: the decoder uses GroupNorm and the encoder keeps its
BatchNorm statistics frozen (ImageNet or checkpoint), while their scale and shift stay trainable.
Training and inference therefore normalize identically, also for batches from a single channel
or of 96 px Warwick crops.
"""

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
import torchvision
from scipy import ndimage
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

FORMAT = "resunet-v2"
IMAGENET = "torchvision ResNet34_Weights.IMAGENET1K_V1 (resnet34-b627a593.pth)"
DISTANCE_SCALE = 4.0
PADDING_MULTIPLE = 32
DECODER_CHANNELS = (256, 128, 64, 64, 32)
GROUP_NORM_GROUPS = 8
DEFAULTS = {
    "steps": 1000,
    "batch_size": 8,
    "lr": 0.0003,
    "weight_decay": 0.0001,
    "precision": "float32",
    "device": "cpu",
    "workers": 0,
    "log_every": 100,
    "checkpoint_every": 500,
}


def _convolutions(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions with group normalization and ReLU.

    Args:
        in_channels: input channels.
        out_channels: output channels.

    Returns:
        Decoder block.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(GROUP_NORM_GROUPS, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(GROUP_NORM_GROUPS, out_channels),
        nn.ReLU(inplace=True),
    )


class ResidualUNet(nn.Module):
    """U-Net with a ResNet-34 encoder that adds a correction to the fill channel."""

    def __init__(self, imagenet: bool = False) -> None:
        """Build the network.

        Args:
            imagenet: initialize the encoder with ImageNet weights (download with hash check).
        """
        super().__init__()
        encoder = torchvision.models.resnet34(weights="IMAGENET1K_V1" if imagenet else None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.encoder = nn.ModuleList([encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4])
        # Skip connections from deep to shallow: layer3, layer2, layer1, stem, inputs.
        skip_channels = (256, 128, 64, 64, 3)
        channels, blocks = 512, []
        for skip, out_channels in zip(skip_channels, DECODER_CHANNELS):
            blocks.append(_convolutions(channels + skip, out_channels))
            channels = out_channels
        self.decoder = nn.ModuleList(blocks)
        self.head = nn.Conv2d(channels, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def train(self, mode: bool = True) -> "ResidualUNet":
        """Set the training mode but keep the encoder BatchNorm layers on their running statistics.

        Args:
            mode: training mode for all other layers.

        Returns:
            The network.
        """
        super().train(mode)
        for module in [*self.stem.modules(), *self.encoder.modules()]:
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Predict the normalized image.

        Args:
            inputs: fill, mask and distance, shape (batch, 3, height, width), sides divisible by 32.

        Returns:
            Fill plus correction, shape (batch, height, width).
        """
        stem = self.stem(inputs)
        features = [inputs, stem]
        hidden = self.pool(stem)
        for layer in self.encoder:
            hidden = layer(hidden)
            features.append(hidden)
        hidden = features.pop()
        for block, skip in zip(self.decoder, reversed(features)):
            hidden = nn.functional.interpolate(hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hidden = block(torch.cat([hidden, skip], dim=1))
        return inputs[:, 0, :, :] + self.head(hidden)[:, 0, :, :]


def features(image: np.ndarray, mask: np.ndarray, mask_kind: str) -> np.ndarray:
    """Network inputs from the visible pixels of one normalized image.

    Args:
        image: normalized image, NaN where mask is True, shape (height, width).
        mask: True for missing pixels, shape (height, width).
        mask_kind: task type; cutoff uses the median fill like axes.

    Returns:
        Fill, mask and scaled log distance to the nearest visible pixel, shape (3, height, width).
    """
    fill = axes(Input(image, mask, "", mask_kind, {}, 0)).mean
    distance = ndimage.distance_transform_edt(mask)
    return np.stack((fill, mask, np.log1p(distance) / DISTANCE_SCALE)).astype(np.float32)


def compute_loss(network: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Holdout loss of a network on a batch.

    Args:
        network: residual U-Net.
        batch: "inputs" (batch, 3, height, width), "target" and "holdout" (batch, height, width).

    Returns:
        Scalar loss.
    """
    return holdout_loss(network(batch["inputs"]), batch)


def load_networks(checkpoint: str | Path | None, device: torch.device, imagenet: bool = False) -> dict[str, ResidualUNet]:
    """Create both networks, optionally from a checkpoint.

    Args:
        checkpoint: file written by save_networks, or None.
        device: target device.
        imagenet: without checkpoint, start the encoders from ImageNet weights.

    Returns:
        Network per family.
    """
    networks = {family: ResidualUNet(imagenet and checkpoint is None) for family in FAMILIES}
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            raise ValueError(f"{checkpoint}: expected {FORMAT} checkpoint")
        for family, network in networks.items():
            network.load_state_dict(state["networks"][family])
    return {family: network.to(device) for family, network in networks.items()}


def save_networks(networks: dict[str, ResidualUNet], path: str | Path, metadata: dict) -> None:
    """Write both networks and plain metadata to one file.

    Args:
        networks: network per family.
        path: destination.
        metadata: JSON-like metadata such as the training log.
    """
    torch.save(
        {
            "format": FORMAT,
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
    log = train_networks(networks, streams, compute_loss, config, state_folder("resunet", identity))
    save_networks(networks, destination, {"log": log, "families": sorted(streams), "images": len(identity["images"])})


def build(config: dict) -> Callable[[Input], Prediction]:
    """Load the checkpoint once per rotation and return the reconstructor.

    Args:
        config: method params with the resolved "checkpoint".

    Returns:
        Function from Input to Prediction in original units.
    """
    config = {**DEFAULTS, **config}
    device = torch.device(config["device"])
    networks = {family: network.eval() for family, network in load_networks(config.get("checkpoint"), device).items()}

    @torch.inference_mode()
    def predict(x: Input) -> Prediction:
        visible = x.image[~x.mask].astype(np.float64)
        center, scale = visible.mean(), visible.std() or 1.0
        inputs = features((x.image - center) / scale, x.mask, x.mask_kind)
        height, width = x.image.shape
        padded = np.pad(
            inputs,
            ((0, 0), (0, -height % PADDING_MULTIPLE), (0, -width % PADDING_MULTIPLE)),
            mode="reflect",
        )
        family = family_of(x.dataset)
        output = networks[family](torch.from_numpy(padded)[None, :, :, :].to(device))
        mean = output[0, :height, :width].float().cpu().numpy() * scale + center
        return Prediction(mean, metadata={"family": family, "device": str(device)})

    return predict
