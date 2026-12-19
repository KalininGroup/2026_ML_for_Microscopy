"""LaMa: Fourier-convolution inpainting network that predicts the missing pixels directly.

Starts from the big-lama photo generator (examples/lama_convert.py), one network for the scanning
probe channels and one for STEM in a shared checkpoint. The gray image is repeated over the three
input channels; its visible range maps to 0.1 to 0.9, so the sigmoid output can reach a little
beyond it. The output is the mean over the three channels, mapped back to original units.
BatchNorm statistics stay frozen, so training and inference compute identically. The Fourier
units always run in float32; float16 autocast is an option for the convolutions only.
"""

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from examples.lama_ffc import BIG_LAMA, FFCResNetGenerator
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

FORMAT = "lama-v1"
RANGE_LOW, RANGE_HIGH = 0.1, 0.9
PADDING_MULTIPLE = 8
DEFAULTS = {
    "steps": 1000,
    "batch_size": 8,
    "lr": 0.00003,
    "weight_decay": 0.0,
    "precision": "float32",
    "device": "cpu",
    "workers": 0,
    "log_every": 100,
    "checkpoint_every": 500,
}


class LamaInpainter(nn.Module):
    """big-lama generator on one gray channel in normalized units, BatchNorm statistics frozen."""

    def __init__(self) -> None:
        """Build the generator with the big-lama layout (random weights)."""
        super().__init__()
        self.generator = FFCResNetGenerator(**BIG_LAMA)

    def train(self, mode: bool = True) -> "LamaInpainter":
        """Set the training mode but keep every BatchNorm layer on its running statistics.

        Args:
            mode: training mode for all other layers.

        Returns:
            The network.
        """
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Inpaint normalized images.

        Args:
            inputs: image with zeros in the gaps and the mask (1 = missing), shape (batch, 2, height, width),
                sides divisible by 8.

        Returns:
            Prediction in the units of the input image, shape (batch, height, width).
        """
        image = inputs[:, 0, :, :].float()
        mask = inputs[:, 1, :, :].float()
        visible = mask < 0.5
        low = torch.where(visible, image, torch.inf).amin(dim=(1, 2), keepdim=True)
        high = torch.where(visible, image, -torch.inf).amax(dim=(1, 2), keepdim=True)
        span = (high - low).clamp_min(1e-6)
        scaled = torch.where(visible, RANGE_LOW + (RANGE_HIGH - RANGE_LOW) * (image - low) / span, 0.0)
        generator_input = torch.cat([scaled[:, None, :, :].expand(-1, 3, -1, -1), mask[:, None, :, :]], dim=1)
        output = self.generator(generator_input).float().mean(dim=1)
        return low + (output - RANGE_LOW) / (RANGE_HIGH - RANGE_LOW) * span


def features(image: np.ndarray, mask: np.ndarray, mask_kind: str) -> np.ndarray:
    """Network inputs from one normalized image.

    Args:
        image: normalized image, NaN where mask is True, shape (height, width).
        mask: True for missing pixels, shape (height, width).
        mask_kind: task type, unused by LaMa.

    Returns:
        Image with zeros in the gaps and the mask, shape (2, height, width).
    """
    return np.stack((np.where(mask, 0.0, image), mask)).astype(np.float32)


def compute_output(network: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Normalized prediction of a network on a batch.

    Args:
        network: LaMa inpainter.
        batch: "inputs" (batch, 2, height, width).

    Returns:
        Prediction, shape (batch, height, width).
    """
    return network(batch["inputs"])


def compute_loss(network: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Holdout loss of a network on a batch.

    Args:
        network: LaMa inpainter.
        batch: "inputs" (batch, 2, height, width), "target" and "holdout" (batch, height, width).

    Returns:
        Scalar loss.
    """
    return holdout_loss(network(batch["inputs"]), batch)


def load_networks(checkpoint: str | Path | None, device: torch.device, generator: str | Path | None = None) -> dict[str, LamaInpainter]:
    """Create both networks from a LaMa checkpoint or from the converted photo generator.

    Args:
        checkpoint: file written by save_networks, or None.
        device: target device.
        generator: without checkpoint, pure tensor file from examples/lama_convert.py.

    Returns:
        Network per family.
    """
    networks = {family: LamaInpainter() for family in FAMILIES}
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            raise ValueError(f"{checkpoint}: expected {FORMAT} checkpoint")
        for family, network in networks.items():
            network.load_state_dict(state["networks"][family], strict=True)
    elif generator is not None:
        weights = torch.load(generator, map_location="cpu", weights_only=True)
        for network in networks.values():
            network.generator.load_state_dict(weights, strict=True)
    return {family: network.to(device) for family, network in networks.items()}


def save_networks(networks: dict[str, LamaInpainter], path: str | Path, metadata: dict) -> None:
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
    log = train_networks(networks, streams, compute_loss, config, state_folder("lama", identity))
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
