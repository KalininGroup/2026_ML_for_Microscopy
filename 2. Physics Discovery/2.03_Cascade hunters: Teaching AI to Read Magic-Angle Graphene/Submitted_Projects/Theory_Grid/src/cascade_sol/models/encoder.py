from itertools import pairwise

import torch
from torch import Tensor, nn

from cascade_sol.config import EncoderConfig

_INPUT_CHANNELS = 3
_NORMALIZATION_GROUPS = 8


class Encoder(nn.Module):
    def __init__(self, config: EncoderConfig, map_shape: tuple[int, int]):
        super().__init__()
        self.convolutions = _build_convolutions(config)
        with torch.no_grad():
            example = self.convolutions(torch.zeros(1, _INPUT_CHANNELS, *map_shape))
        self.to_features = nn.Sequential(
            nn.Flatten(),
            nn.SiLU(),
            nn.Linear(example.numel(), 2 * config.feature_count),
            nn.SiLU(),
            nn.Linear(2 * config.feature_count, config.feature_count),
        )

    def forward(self, maps: Tensor) -> Tensor:
        return self.to_features(self.convolutions(_input_channels(maps)))


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.residual = nn.Sequential(
            _normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            _normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, images: Tensor) -> Tensor:
        return images + self.residual(images)


def _build_convolutions(config: EncoderConfig) -> nn.Sequential:
    first_channels = config.stage_channels[0]
    last_channels = config.stage_channels[-1]

    def residual_blocks(channels: int) -> list[nn.Module]:
        return [_ResidualBlock(channels) for _ in range(config.blocks_per_stage)]

    layers = [
        nn.Conv2d(_INPUT_CHANNELS, first_channels, kernel_size=4, stride=2, padding=1),
        *residual_blocks(first_channels),
    ]
    for channels, next_channels in pairwise(config.stage_channels):
        layers.append(nn.Conv2d(channels, next_channels, kernel_size=3, stride=2, padding=1))
        layers.extend(residual_blocks(next_channels))
    return nn.Sequential(
        *layers,
        _normalization(last_channels),
        nn.SiLU(),
        nn.Conv2d(last_channels, config.output_channels, kernel_size=1),
    )


def _normalization(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(_NORMALIZATION_GROUPS, channels)


def _input_channels(maps: Tensor) -> Tensor:
    is_measured = maps.isfinite()
    signal = maps.nan_to_num(0).float()
    scaled_signal = signal / 4
    compressed_signal = torch.asinh(4 * signal) / 2
    channels = torch.stack([scaled_signal, compressed_signal, is_measured.float()], dim=1)
    return channels.contiguous(memory_format=torch.channels_last)
