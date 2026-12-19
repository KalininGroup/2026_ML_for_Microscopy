"""An analytic disjoint backward must leave the learning problem unchanged."""

from __future__ import annotations

import pytest
import torch
from area_objective import area_loss
from strict_quadrants import quadrant_means, strict_area
from torch.nn import functional as F


@pytest.mark.parametrize("shape", [(3, 4, 8), (2, 6, 14), (1, 256, 256)])
def test_forward_and_jacobian(shape: tuple[int, int, int]) -> None:
    """Check exact pooling and the derivative on rectangular arrays."""
    g = torch.Generator().manual_seed(7)
    pixels = torch.randn(shape, generator=g, dtype=torch.float64, requires_grad=True)
    ref = F.adaptive_avg_pool2d(pixels, (2, 2))
    got = quadrant_means(pixels)
    assert torch.equal(ref, got)
    cotangent = torch.rand(ref.shape, generator=g, dtype=torch.float64)
    expected = torch.autograd.grad(ref, pixels, cotangent)[0]
    grad = torch.autograd.grad(got, pixels, cotangent)[0]
    torch.testing.assert_close(grad, expected, rtol=2e-15, atol=2e-16)


@pytest.mark.parametrize("shape", [(3, 6, 9), (3, 7, 10), (3, 7, 7), (4, 16), (2, 2, 4, 4)])
def test_reject_overlap(shape: tuple[int, ...]) -> None:
    """Refuse any bin layout that would skip or duplicate pixels."""
    with pytest.raises(ValueError, match="Even spatial"):
        quadrant_means(torch.zeros(shape))


@pytest.mark.parametrize("groups", [[0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 2, 2, 3], [0]])
def test_pair_loss_and_gradient(groups: list[int]) -> None:
    """Compare the full loss with and without singleton groups."""
    g = torch.Generator().manual_seed(1702)
    x = torch.randn((len(groups), 2, 8, 12), dtype=torch.float64, generator=g, requires_grad=True)
    y = torch.rand((len(groups), 8, 12), dtype=torch.float64, generator=g)
    fields = torch.tensor(groups)
    ref = area_loss(x, y, fields)
    got = strict_area(x, y, fields)
    assert torch.equal(ref, got)
    torch.testing.assert_close(
        torch.autograd.grad(got, x)[0], torch.autograd.grad(ref, x)[0], rtol=2e-14, atol=2e-16
    )
