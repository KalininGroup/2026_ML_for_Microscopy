import torch
from torch import Tensor, nn

from cascade_sol.config import FlowConfig
from cascade_sol.models.spline import RationalQuadraticSpline

_LARGEST_LOG_SCALE = 2.0


class SplineFlow(nn.Module):
    def __init__(self, dimensions: int, context_size: int, config: FlowConfig):
        super().__init__()
        self.blocks = nn.ModuleList(
            _AutoregressiveBlock(dimensions, context_size, config) for _ in range(config.blocks)
        )

    def encode(self, labels: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        values = labels
        log_determinant = torch.zeros_like(labels[..., 0])
        for block in self.blocks:
            values, block_log_determinant = block.encode(values, context)
            log_determinant = log_determinant + block_log_determinant
        return values, log_determinant

    def decode(self, noise: Tensor, context: Tensor) -> Tensor:
        values = noise
        for block in reversed(self.blocks):
            values = block.decode(values, context)
        return values


class _AutoregressiveBlock(nn.Module):
    def __init__(self, dimensions: int, context_size: int, config: FlowConfig):
        super().__init__()
        self.transforms = nn.ModuleList(
            _ConditionalTransform(previous_dimensions + context_size, config)
            for previous_dimensions in range(dimensions)
        )

    def encode(self, inputs: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        outputs, log_slopes = [], []
        for dimension, transform in enumerate(self.transforms):
            condition = torch.cat([inputs[..., :dimension], context], dim=-1)
            output, log_slope = transform.encode(inputs[..., dimension], condition)
            outputs.append(output)
            log_slopes.append(log_slope)
        in_reversed_order = torch.stack(outputs[::-1], dim=-1)
        return in_reversed_order, torch.stack(log_slopes).sum(dim=0)

    def decode(self, outputs: Tensor, context: Tensor) -> Tensor:
        outputs = outputs.flip(-1)
        inputs = outputs[..., :0]
        for dimension, transform in enumerate(self.transforms):
            condition = torch.cat([inputs, context], dim=-1)
            value = transform.decode(outputs[..., dimension], condition)
            inputs = torch.cat([inputs, value[..., None]], dim=-1)
        return inputs


class _ConditionalTransform(nn.Module):
    def __init__(self, condition_size: int, config: FlowConfig):
        super().__init__()
        self.spline_bound = config.spline_bound
        self.output_sizes = [1, 1, RationalQuadraticSpline.parameter_count(config.spline_segments)]
        self.network = nn.Sequential(
            nn.Linear(condition_size, config.hidden_units),
            nn.SiLU(),
            nn.Linear(config.hidden_units, config.hidden_units),
            nn.SiLU(),
            _zero_linear(config.hidden_units, sum(self.output_sizes)),
        )

    def encode(self, value: Tensor, condition: Tensor) -> tuple[Tensor, Tensor]:
        shift, log_scale, spline = self._predict_transform(condition)
        standardized = (value - shift) * torch.exp(-log_scale)
        encoded, log_slope = spline.forward(standardized)
        return encoded, log_slope - log_scale

    def decode(self, encoded: Tensor, condition: Tensor) -> Tensor:
        shift, log_scale, spline = self._predict_transform(condition)
        standardized = spline.inverse(encoded)
        return standardized * torch.exp(log_scale) + shift

    def _predict_transform(
        self, condition: Tensor
    ) -> tuple[Tensor, Tensor, RationalQuadraticSpline]:
        outputs = self.network(condition)
        shift, raw_log_scale, spline_parameters = outputs.split(self.output_sizes, dim=-1)
        log_scale = _LARGEST_LOG_SCALE * torch.tanh(raw_log_scale / _LARGEST_LOG_SCALE)
        spline = RationalQuadraticSpline(spline_parameters, self.spline_bound)
        return shift.squeeze(-1), log_scale.squeeze(-1), spline


def _zero_linear(input_size: int, output_size: int) -> nn.Linear:
    layer = nn.Linear(input_size, output_size)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer
