import math

import torch
from torch import Tensor, nn

from cascade_sol.config import FlowConfig
from cascade_sol.models.flow import SplineFlow


class NormalizingFlowMap(nn.Module):
    def __init__(self, config: FlowConfig, feature_count: int, grid_labels: Tensor):
        super().__init__()
        self.config = config
        octaves = torch.arange(config.noise_level_frequencies)
        self.register_buffer("frequencies", math.pi * 2.0**octaves)
        self.register_buffer("grid_labels", grid_labels)

        label_dimensions = grid_labels.shape[1]
        self.context_network = nn.Sequential(
            nn.Linear(feature_count + 2 * len(octaves), config.hidden_units),
            nn.SiLU(),
            nn.Linear(config.hidden_units, config.hidden_units),
            nn.SiLU(),
        )
        self.flow = SplineFlow(label_dimensions, config.hidden_units, config)

    def loss(self, features: Tensor, cascades: Tensor) -> Tensor:
        draws = self.config.noise_draws_per_map
        features = features.expand(draws, -1, -1)
        labels = self.grid_labels[cascades].expand(draws, -1, -1)

        noise_levels = self.config.max_noise_level * torch.rand_like(labels[..., :1])
        noisy_labels = (1 - noise_levels) * labels + noise_levels * torch.randn_like(labels)
        log_densities = self.log_density(noisy_labels, features, noise_levels)
        label_dimensions = labels.shape[-1]
        return -log_densities.mean() / label_dimensions

    def log_posterior(self, features: Tensor) -> Tensor:
        features = features[:, None].expand(-1, len(self.grid_labels), -1)
        noise_levels = torch.full_like(features[..., :1], self.config.readout_noise_level)
        candidates = (1 - noise_levels) * self.grid_labels
        return self.log_density(candidates, features, noise_levels).log_softmax(dim=-1)

    def log_density(self, noisy_labels: Tensor, features: Tensor, noise_levels: Tensor) -> Tensor:
        phases = noise_levels * self.frequencies
        context = self.context_network(torch.cat([features, phases.sin(), phases.cos()], dim=-1))
        noise, log_determinant = self.flow.encode(noisy_labels, context)
        log_normal_density = -0.5 * (noise**2 + math.log(2 * math.pi)).sum(dim=-1)
        return log_normal_density + log_determinant
