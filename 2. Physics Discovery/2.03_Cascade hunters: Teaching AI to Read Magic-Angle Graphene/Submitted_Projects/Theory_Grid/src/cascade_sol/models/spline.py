import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

_SMALLEST_SEGMENT_SHARE = 1e-3
_SMALLEST_SLOPE = 1e-3
_RAW_VALUE_OF_SLOPE_ONE = math.log(math.expm1(1 - _SMALLEST_SLOPE))


class _Segment(NamedTuple):
    left: Tensor
    width: Tensor
    bottom: Tensor
    height: Tensor
    left_slope: Tensor
    right_slope: Tensor

    @property
    def mean_slope(self) -> Tensor:
        return self.height / self.width

    @property
    def slope_excess(self) -> Tensor:
        return self.left_slope + self.right_slope - 2 * self.mean_slope


class RationalQuadraticSpline:
    def __init__(self, raw_parameters: Tensor, bound: float):
        segments = (raw_parameters.shape[-1] + 1) // 3
        raw_widths, raw_heights, raw_slopes = raw_parameters.split(
            [segments, segments, segments - 1], dim=-1
        )
        inner_slopes = _SMALLEST_SLOPE + F.softplus(raw_slopes + _RAW_VALUE_OF_SLOPE_ONE)

        self.bound = bound
        self.widths, self.x_edges = _partition(raw_widths, bound)
        self.heights, self.y_edges = _partition(raw_heights, bound)
        self.slopes = F.pad(inner_slopes, (1, 1), value=1.0)

    @staticmethod
    def parameter_count(segments: int) -> int:
        return 3 * segments - 1

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        clamped_x = x.clamp(-self.bound, self.bound)
        segment = self._segment_around(clamped_x, self.x_edges)

        progress = ((clamped_x - segment.left) / segment.width).clamp(0, 1)
        remainder = 1 - progress
        denominator = segment.mean_slope + segment.slope_excess * progress * remainder

        height_numerator = (
            segment.mean_slope * progress**2 + segment.left_slope * progress * remainder
        )
        y = segment.bottom + segment.height * height_numerator / denominator

        slope_numerator = (
            segment.right_slope * progress**2
            + 2 * segment.mean_slope * progress * remainder
            + segment.left_slope * remainder**2
        )
        log_slope = 2 * torch.log(segment.mean_slope / denominator) + torch.log(slope_numerator)

        is_inside = x.abs() < self.bound
        return torch.where(is_inside, y, x), torch.where(is_inside, log_slope, 0.0)

    def inverse(self, y: Tensor) -> Tensor:
        clamped_y = y.clamp(-self.bound, self.bound)
        segment = self._segment_around(clamped_y, self.y_edges)

        rise = clamped_y - segment.bottom
        bend = rise * segment.slope_excess
        quadratic = segment.height * (segment.mean_slope - segment.left_slope) + bend
        linear = segment.height * segment.left_slope - bend
        constant = -segment.mean_slope * rise
        discriminant = (linear**2 - 4 * quadratic * constant).clamp(min=0)
        progress = (2 * constant / (-linear - discriminant.sqrt())).clamp(0, 1)

        x = segment.left + progress * segment.width
        return torch.where(y.abs() < self.bound, x, y)

    def _segment_around(self, position: Tensor, edges: Tensor) -> _Segment:
        inner_edges = edges[..., 1:-1].contiguous()
        index = torch.searchsorted(inner_edges, position[..., None])

        def select(values: Tensor) -> Tensor:
            return values.gather(-1, index).squeeze(-1)

        return _Segment(
            left=select(self.x_edges),
            width=select(self.widths),
            bottom=select(self.y_edges),
            height=select(self.heights),
            left_slope=select(self.slopes[..., :-1]),
            right_slope=select(self.slopes[..., 1:]),
        )


def _partition(raw_sizes: Tensor, bound: float) -> tuple[Tensor, Tensor]:
    shared_size = 1 - raw_sizes.shape[-1] * _SMALLEST_SEGMENT_SHARE
    shares = _SMALLEST_SEGMENT_SHARE + shared_size * raw_sizes.softmax(dim=-1)
    sizes = 2 * bound * shares
    edges = F.pad(sizes.cumsum(dim=-1), (1, 0)) - bound
    return sizes, edges
