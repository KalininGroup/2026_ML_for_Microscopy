"""Independent geometric and payment checks for the exact two-mask midpoint."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scale_centre as centre
from field_replay import Replay
from scale_centre_score import precision_limits, score


def test_minimax_and_converse_by_exhaustion() -> None:
    """All four-pixel examples with even directions, all binary masks as alternatives."""
    masks = np.array(list(product([False, True], repeat=4))).reshape(-1, 2, 2)
    rank = np.array([[0.5, 0.3], [0.1, 0.7]])
    seen = 0
    for a, b in product(masks, repeat=2):
        x, y = a & ~b, b & ~a
        if x.sum() % 2 or y.sum() % 2:
            continue
        result = centre.split(a, b, rank)
        dist = np.maximum((masks ^ a).sum((1, 2)), (masks ^ b).sum((1, 2)))
        assert dist.min() * 2 == (a ^ b).sum()
        optimal = (dist == dist.min()) & (2 * masks.sum((1, 2)) == a.sum() + b.sum())
        halves = ((masks & x).sum((1, 2)) * 2 == x.sum()) & (
            (masks & y).sum((1, 2)) * 2 == y.sum()
        )
        assert np.array_equal(optimal, halves & (masks[:, a == b] == a[a == b]).all(axis=1))
        assert np.array_equal(
            result["centre"], masks[optimal][(masks[optimal] * rank).sum((1, 2)).argmax()]
        )
        assert np.array_equal(result["centre"] ^ (x | y), (a & b) | ((x | y) & ~result["centre"]))
        seen += 1
    assert seen == 72


def test_pooled_half_can_fail_minimax() -> None:
    """At the same total, the highest-scoring positions can all come from one source."""
    a = np.eye(2, dtype=bool)
    result = centre.split(a, ~a, a.astype(float))
    assert np.array_equal(result["pooled"], a)
    assert (result["centre"] ^ a).sum() == 2
    assert result["ties"].all()
    assert result["centre"].ravel().tolist() == [True, True, False, False]


def test_worst_truth_even_with_exact_area() -> None:
    """Perfect area can coincide with zero intersection over union."""
    a = np.ones((2, 2), bool)
    m = centre.split(a, ~a, np.array([[0.9, 0.8], [0.2, 0.1]]))["centre"]
    truth = ~m
    assert m.sum() == truth.sum()
    assert (truth & m).sum() == 0
    assert (m ^ truth).sum() > (a ^ truth).sum()


def test_stable_order_and_cutoff_ties() -> None:
    """Cutoff ties are counted only when members of the tie differ in decision."""
    rng = np.random.default_rng(42)
    for n in range(0, 100, 2):
        scores = rng.integers(0, 10, size=n)
        order = np.argsort(-scores, kind="stable")
        keep, ties = centre.best_half(scores)
        assert np.array_equal(np.flatnonzero(keep), np.sort(order[: n // 2]))
        assert set(scores[ties]) == set(scores[keep]) & set(scores[~keep])


def test_nested_constants_and_quota() -> None:
    """Use a smaller reference lattice and recompute each disagreement from coordinates."""
    rng = np.random.default_rng(512)
    for _ in range(23):
        p, q = rng.uniform(size=(3, 3)), rng.uniform(size=(6, 6))
        m = centre.construct(p, q)
        a, b = m["a"], m["b"]
        for k in ("centre", "pooled", "rank256", "rank512", "global"):
            assert 2 * m[k].sum() == a.sum() + b.sum()
        assert m["native512"].sum() == b.sum()
        assert not ((a == b) & (m["centre"] != a)).any()
        assert 2 * (m["centre"] ^ a).sum() == (a ^ b).sum()


def test_disallowed_geometry_and_values() -> None:
    """An odd directional quota must fail even when the average count is an integer."""
    a = np.array([[True, False], [False, False]])
    with pytest.raises(ValueError, match="even"):
        centre.split(a, ~a, a.astype(float))
    with pytest.raises(ValueError, match="nested"):
        centre.construct(a, a)
    with pytest.raises(ValueError, match="nested"):
        centre.construct(np.full((1, 1), np.nan), a)


def test_packed_round_trip_and_extra_bytes() -> None:
    """Sealed binary masks have an exact length and no implicit serialisation."""
    rng = np.random.default_rng(1701)
    masks = {
        k: rng.integers(0, 2, size=(1024, 1024), dtype=np.uint8).astype(bool) for k in centre.PACK
    }
    raw = centre.encode(masks)
    assert all(np.array_equal(masks[k], v) for k, v in centre.decode(raw).items())
    for bad in (raw[:-1], raw + b"x"):
        with pytest.raises(ValueError, match="payload"):
            centre.decode(bad)


@pytest.mark.parametrize(("fight", "used"), [(False, 1), (True, 2)])
def test_attach_does_not_add_requests(*, fight: bool, used: int) -> None:
    """The stopping rule alone determines which file IDs become available."""
    paid = []

    def loader(roi: str, view: str) -> np.ndarray:
        """Record each acquisition and encode it in a constant image."""
        assert roi == "synthetic"
        paid.append(view)
        return np.full((1024, 1024), len(paid), dtype=np.uint8)

    class Predict:
        def get(self, image: np.ndarray, train: int, side: int) -> Any:
            """Require matched training and prediction grids for the synthetic surface."""
            assert train == side
            value = float(fight and side == 512 and image[0, 0] == 1)
            return SimpleNamespace(probability=np.full((side, side), value, dtype=np.float32))

    metadata = {
        "roi": "synthetic",
        "crop_yxhw": [0, 0, 1024, 1024],
        "views": {k: {"dwell_s": 5e-7} for k in ("bse_low", "se_low")},
    }
    stream = Replay(metadata, loader)
    bank: Any = Predict()
    action, masks = centre.attach(stream, bank)
    assert paid == action["requested"] == ["bse_low", "se_low"][:used]
    assert stream.cost == used * 1024**2 / 2
    assert action["prediction_fraction"] == masks["centre"].mean()


def test_quota_ceiling_and_split_tie_extremes() -> None:
    """Compare every four-pixel best-half assignment with every binary tracing."""
    masks = np.array(list(product([False, True], repeat=4))).reshape(-1, 2, 2)
    a = np.eye(2, dtype=bool)
    b = ~a
    choices = masks[(masks[:, a].sum(1) == 1) & (masks[:, b].sum(1) == 1)]
    for rank in (np.ones((2, 2)), np.array([[2, 2], [2, 1]]), np.arange(4).reshape(2, 2)):
        result = centre.split(a, b, rank)
        order = (choices * rank).sum((1, 2))
        for y in masks:
            tp = (choices & y).sum((1, 2))
            best_score_tp = tp[order == order.max()]
            bounds = precision_limits(a, b, result["centre"], result["ties"], y)
            assert bounds == (best_score_tp.min(), best_score_tp.max(), tp.max())


def test_error_accounting_and_symmetry() -> None:
    """TP gains map linearly to reductions in total pixel disagreement."""
    rng = np.random.default_rng(42)
    for _ in range(25):
        a, b = rng.random((4, 4)), rng.random((8, 8))
        masks = centre.construct(a, b)
        target = rng.random((16, 16)) > 0.6
        row = score(masks, target)
        average = ((target ^ masks["a"]).sum() + (target ^ masks["b"]).sum()) / 2
        assert average - (target ^ masks["centre"]).sum() == 2 * row["uniform_gain"]
        assert row["ceiling_iou"] >= row["centre_iou"]
        assert row["centre_iou"] >= row["worst_tie_iou"]
        assert row["centre_iou"] <= row["best_tie_iou"]
        assert row["pooled_agreements_changed"] == 0


def test_false_quota_even_with_matching_counts() -> None:
    """A rank-only pooled solution can have the correct area and the wrong radius."""
    a = np.eye(2, dtype=bool)
    with pytest.raises(ValueError, match="Incomplete direction"):
        precision_limits(a, ~a, a, np.zeros_like(a), a)
