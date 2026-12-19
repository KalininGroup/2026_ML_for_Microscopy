"""Synthetic CPU checks of supervision and paired-view errors."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from area_objective import area_loss


def _logits(probability: torch.Tensor) -> torch.Tensor:
    """Construct two-class logits for specified interior foreground probabilities."""
    return torch.stack((torch.zeros_like(probability), probability.logit()), dim=1)


def test_constant_prediction_receives_opposite_updates_on_different_fields() -> None:
    """Agreement alone cannot protect the same prediction across dissimilar fields."""
    logits = torch.zeros(4, 2, 4, 4, requires_grad=True)
    targets = torch.tensor([0.2, 0.2, 0.8, 0.8])[:, None, None].expand(4, 4, 4)
    loss = area_loss(logits, targets, torch.tensor([7, 7, 31, 31]))
    assert loss.ndim == 0
    assert loss.item() == pytest.approx(0.275)
    (grad,) = torch.autograd.grad(loss, logits)
    assert (grad[:2, 1] > 0).all()
    assert (grad[2:, 1] < 0).all()
    torch.testing.assert_close(grad[:, 0], -grad[:, 1])


def test_local_pairing_detects_opposite_errors_that_cancel_globally() -> None:
    """Both fields have 40% area, with opposite 20 pp errors in each quadrant."""
    view = torch.tensor([[0.2, 0.6], [0.6, 0.2]])
    logits = _logits(torch.stack((view, view.flip(0)))).requires_grad_()
    targets = torch.full((2, 2, 2), 0.4)
    assert area_loss(logits, targets, torch.arange(2)).item() == pytest.approx(0)
    paired = area_loss(logits, targets, torch.tensor([4, 4]))
    assert paired.item() == pytest.approx(0.175)
    (grad,) = torch.autograd.grad(paired, logits)
    assert grad[0, 1, 0, 0] < 0 < grad[1, 1, 0, 0]
    assert area_loss(logits - grad, targets, torch.tensor([4, 4])) < paired


def test_preserves_target_differences_and_within_quadrant_rearrangements() -> None:
    """The pair term ignores local changes in the reference and finer spatial shifts."""
    stripe = torch.tensor([[0.1, 0.5], [0.1, 0.5]]).repeat(2, 2)
    probabilities = torch.stack((stripe, stripe.flip(1) + 0.2))
    targets = torch.stack((torch.full_like(stripe, 0.3), torch.full_like(stripe, 0.5)))
    loss = area_loss(_logits(probabilities), targets, torch.tensor([8, 8]))
    assert loss.item() == pytest.approx(0)


def test_singleton_and_unequal_groups_give_each_image_equal_weight() -> None:
    """Average over peers, then rows, with zero paired contribution for a singleton."""
    logits = _logits(torch.tensor([0.1, 0.9, 0.3, 0.3, 0.7, 0.2])[:, None, None])
    targets = torch.full((6, 1, 1), 0.5)
    direct = area_loss(logits, targets, torch.arange(6))
    paired = area_loss(logits, targets, torch.tensor([1, 1, 2, 2, 2, 3]))
    assert (paired - direct).item() == pytest.approx((2 * 0.375 + 2 * 0.175) / 6)
    single = area_loss(logits[-1:], targets[-1:], torch.tensor([3]))
    assert single.item() == pytest.approx(0.275)


def test_loss_and_gradients_follow_a_permutation_and_group_renaming() -> None:
    """Reordering the training batch or renaming field IDs has no effect."""
    generator = torch.Generator().manual_seed(19)
    logits = torch.randn(5, 2, 3, 5, generator=generator, requires_grad=True)
    targets = torch.rand(5, 3, 5, generator=generator)
    groups = torch.tensor([4, 0, 4, 0, 4])
    order = torch.tensor([2, 4, 1, 3, 0])
    original = area_loss(logits, targets, groups)
    reordered = area_loss(logits[order], targets[order], 11 - groups[order])
    torch.testing.assert_close(original, reordered)
    torch.testing.assert_close(
        torch.autograd.grad(original, logits)[0],
        torch.autograd.grad(reordered, logits)[0],
    )


def test_small_errors_are_smooth_and_differentiable() -> None:
    """Check both derivatives against finite differences within the smoothing region."""
    logits = _logits(torch.tensor([0.48, 0.52], dtype=torch.float64)[:, None, None])
    logits.requires_grad_()
    targets = torch.full((2, 1, 1), 0.5, dtype=torch.float64)
    groups = torch.tensor([0, 0])
    assert area_loss(logits, targets, groups).item() == pytest.approx(0.008)
    assert torch.autograd.gradcheck(area_loss, (logits, targets, groups))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_extreme_logits_have_finite_loss_and_gradients(dtype: torch.dtype) -> None:
    """Saturation on empty and full masks must not yield NaNs in mixed precision."""
    limit = torch.finfo(dtype).max
    logits = torch.tensor([[limit, -limit], [-limit, limit]], dtype=dtype)[:, :, None, None]
    logits.requires_grad_()
    targets = torch.tensor([1.0, 0.0])[:, None, None]
    loss = area_loss(logits, targets, torch.tensor([1, 2]))
    assert loss.item() == pytest.approx(0.975)
    assert torch.isfinite(torch.autograd.grad(loss, logits)[0]).all()


def test_correct_soft_area_can_hide_a_completely_wrong_binary_mask() -> None:
    """A shared 25% map needs pixel supervision despite zero auxiliary error."""
    targets = torch.zeros(2, 4, 4)
    targets[:, ::2, ::2] = 1
    logits = _logits(torch.full_like(targets, 0.25)).requires_grad_()
    auxiliary = area_loss(logits, targets, torch.tensor([3, 3]))
    assert auxiliary.item() == pytest.approx(0)
    assert logits.argmax(dim=1).count_nonzero() == 0
    assert targets.mean().item() == pytest.approx(0.25)
    ce = F.binary_cross_entropy_with_logits(logits[:, 1] - logits[:, 0], targets)
    (grad,) = torch.autograd.grad(ce + auxiliary, logits)
    assert (grad[:, 1][targets.bool()] < 0).all()
    assert (grad[:, 1][~targets.bool()] > 0).all()


def test_agreement_can_reward_losing_the_only_accurate_view() -> None:
    """Even with sharp masks, a smaller auxiliary loss can mean worse hard MAE."""
    targets = torch.zeros(2, 10, 10)
    targets[:, :, :4] = 1
    mixed = targets.clone()
    mixed[1, :, 4:6] = 1
    shared = targets.clone()
    shared[:, :, 4] = 1
    shared[:, 0, 5] = 1
    groups = torch.tensor([2, 2])
    for masks, expected_errors, expected_loss in (
        (mixed, [0.0, 0.20], 0.1625),
        (shared, [0.11, 0.11], 0.085),
    ):
        logits = torch.stack((1 - masks, masks), dim=1) * 30
        errors = (logits.argmax(dim=1) - targets).mean(dim=(1, 2)).abs()
        torch.testing.assert_close(errors, torch.tensor(expected_errors))
        assert area_loss(logits, targets, groups).item() == pytest.approx(expected_loss)
