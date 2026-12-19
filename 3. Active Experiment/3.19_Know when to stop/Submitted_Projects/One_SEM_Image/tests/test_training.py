"""Check precisely what each training step can see and supervise."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import DATA, FOLDS, SAMPLES, read_csv, read_json, samples, training_rows
from fit import CONFIG, objective, schedule, transform
from network import block_average


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("pool", ["compact", "expanded"])
def test_split_and_order(fold: str, pool: str) -> None:
    """Check all production schedules including the truncated final cycle."""
    if not (DATA / "inventory.csv").is_file():
        pytest.skip("Full archive not present")
    inv = read_csv(DATA / "inventory.csv")
    if len(inv) != 774:
        pytest.skip("Expanded archive not present")
    rows = training_rows(inv, fold, pool)
    excluded = {r["image_id"] for r in inv if r["sample"] in set(SAMPLES) - samples(fold)}
    assert excluded.isdisjoint(r["image_id"] for r in rows)
    assert {r["sample"] for r in rows} == samples(fold)
    assert all(pool == "expanded" or r["compact"] == "1" for r in rows)
    stacks = sorted({r["stack"] for r in rows}, key=int)
    ids = [stacks.index(r["stack"]) for r in rows]
    cfg = read_json(CONFIG)
    for seed in cfg["inputs"]["seed_list"]:
        plan = schedule(ids, cfg["optimizer"]["updates"], 2, 4, seed)
        assert np.array_equal(plan, schedule(ids, 384, 2, 4, seed))
        assert np.array_equal(
            np.asarray(ids)[plan[:, :, 2:]], np.repeat(plan[:, :, :1], 4, axis=2)
        )
        assert set(plan[:, :, 1].flatten()) == set(range(8))
        assert all(g[0, 0] != g[1, 0] for g in plan)
        assert set(np.bincount(plan[:, :, 0].flatten())) == {768 // len(stacks)}
        counts = np.bincount(plan[:, :, 2:].flatten(), minlength=len(rows))
        assert counts.min() >= 1
        for field in range(len(stacks)):
            assert np.ptp(counts[np.asarray(ids) == field]) <= 1


def test_pooling_and_orientations() -> None:
    """Area averaging preserves the fraction and commutes with the common D4."""
    x = torch.randint(0, 2, (4, 32, 32)).float()
    y = block_average(x, 8)
    torch.testing.assert_close(y.mean((-2, -1)), x.mean((-2, -1)))
    for i in range(8):
        torch.testing.assert_close(block_average(transform(x, i), 8), transform(y, i))
    with pytest.raises(ValueError, match="Invalid pooling"):
        block_average(x, 7)


def test_control_losses_are_nested() -> None:
    """At a fixed batch the terms are nonnegative, finite and connected to the logits."""
    scores = torch.randn(8, 2, 10, 10, requires_grad=True)
    truth = torch.rand(2, 10, 10).repeat_interleave(4, dim=0)
    groups = torch.arange(2).repeat_interleave(4)
    conf = read_json(CONFIG)["optimizer"]
    loss = [objective(scores, truth, groups, key, conf) for key in ("base", "area", "pair")]
    assert 0 < loss[0] < loss[1] < loss[2]
    loss[2].backward()
    assert scores.grad is not None
    assert scores.grad.isfinite().all()
    assert (scores.grad.abs().sum((1, 2, 3)) > 0).all()


def test_reject_bad_sets() -> None:
    """Refuse repeated and underfilled specimens and duplicate image slots."""
    with pytest.raises(ValueError, match="Unknown training set"):
        samples("00")
    with pytest.raises(ValueError, match="Incomplete"):
        training_rows([], "01", "compact")
    with pytest.raises(ValueError, match="Invalid batch"):
        schedule([0, 1, 1, 1, 1], 3, 2, 4, 1701)
