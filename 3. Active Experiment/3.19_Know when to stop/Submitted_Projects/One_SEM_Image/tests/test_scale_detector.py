"""Independent enumeration of detector count, ranking and agreement calculations."""

from __future__ import annotations

import itertools
from statistics import fmean

import numpy as np
import pytest
from scale_detector import choices, ranks
from scale_detector_score import assess, limits, stratum


def test_native_label_count_under_fixed_quota() -> None:
    """Every feasible count and both ways of spending a disagreement quota are explicit."""
    rng = np.random.default_rng(413)
    for _ in range(25):
        b, s = rng.choice([0.2, 0.35, 0.5, 0.75, 0.9], size=(2, 4, 4))
        ref = rng.random((8, 8)) < 0.32
        bits = choices(b, s)
        row, parts = assess(bits, ref)
        pooled = b + s >= 1
        native = np.repeat(np.repeat(pooled, 2, axis=0), 2, axis=1)
        assert row["both_pp"] == native.mean() * 100
        assert row["both_iou"] == (native & ref).sum() / (native | ref).sum()
        assert row["change_pp"] == 100 * (
            pooled.mean() - ((b >= 0.5).mean() + (s >= 0.5).mean()) / 2
        )
        for j, part in enumerate(parts):
            ix = np.flatnonzero(((b >= 0.5) == (j == 0)) & ((s >= 0.5) == (j == 1)))
            occ = ref.reshape(4, 2, 4, 2).sum(axis=(1, 3)).ravel()[ix]
            k = int(pooled.ravel()[ix].sum())
            options = list(itertools.combinations(range(len(ix)), k))
            tp = [sum(int(occ[m]) for m in sub) for sub in options]
            assert part["actual"] == occ[pooled.ravel()[ix]].sum()
            assert part["ceiling"] == max(tp)
            assert part["uniform"] == pytest.approx(fmean(tp))
            for name, prob in (("rank_bse", b), ("rank_se", s)):
                values = prob.ravel()[ix]
                ordered = [tuple(sorted(values[m] for m in sub)) for sub in options]
                top = max(ordered)
                expected = fmean(x for x, o in zip(tp, ordered, strict=True) if o == top)
                assert part[name] == pytest.approx(expected)


def test_minimum_unanimous_changes_by_brute_force() -> None:
    """At most one disputed count interval must be crossed before changing an agreement."""
    for i in range(13):
        for disputed in range(13 - i):
            b = disputed // 2
            s = disputed - b
            for t in range(49):
                data = limits(i, b, s, t, 4, 48)
                valid = [k for k in range(13) if abs(k * 4 - t) * 20 <= 48]
                counts = range(i, i + disputed + 1)
                distance = min(abs(x - k) for x in counts for k in valid)
                assert data["unanimous_flips"] == distance
                assert data["dispute_fails"] == bool(distance)
                assert data["dispute_min_pp"] == pytest.approx(
                    100 * min(abs(k * 4 - t) for k in counts) / 48
                )


def test_zero_masks_cannot_change_by_reweighting() -> None:
    """Two blank masks test the lower boundary of a unanimous failure."""
    bits = np.zeros((4, 4), dtype=np.uint8)
    ref = np.zeros((8, 8), dtype=bool)
    ref[:2, :] = True
    entry, parts = assess(bits, ref)
    assert entry["scalar_min_pp"] == entry["dispute_min_pp"] == 25
    assert entry["unanimous_flips"] == 4
    assert all(p["size"] == 0 for p in parts)
    assert entry["both_iou"] == 0


def test_disjoint_cues_beat_all_scalar_blends() -> None:
    """Complementary detections can restore more area than either scalar permits."""
    p = np.full((4, 4), 0.25)
    p[:2] = 0.875
    q = np.flipud(p)
    entry, _ = assess(choices(p, q), np.ones_like(p, dtype=bool))
    assert entry["scalar_fails"] == 1
    assert entry["dispute_fails"] == 0
    assert entry["both_error"] == 0


def test_every_cutoff_tie_is_fair() -> None:
    """At an exact tie, the spatial reference cannot break ties during selection."""
    values = np.full(4, 0.25)
    code = ranks(values, 2)
    assert np.all(code == 2)
    assert ranks(values, 0).sum() == 0
    assert ranks(values, 4).sum() == 4
    bits = np.array([5, 1, 1, 5], dtype=np.uint8) + (code << 3) + (code << 5)
    v = stratum(bits, np.array([2, 0, 1, 2]))
    assert v["rank_se"] == v["rank_bse"] == v["uniform"] == 2.5


@pytest.mark.parametrize("bad", [np.nan, -0.01, 1.1])
def test_bad_probabilities(bad: float) -> None:
    """Invalid source values cannot become silent all-negative votes."""
    with pytest.raises(ValueError, match="probability"):
        choices(np.array([[bad]]), np.ones((1, 1)))


@pytest.mark.parametrize("bad", [4, 3, 128, 64])
def test_bad_agreement(bad: int) -> None:
    """Reconstructed bits cannot contain a changed agreement or gratuitous rank bit."""
    with pytest.raises(ValueError, match="Invalid"):
        assess(np.full((4, 4), bad, dtype=np.uint8), np.zeros((4, 4), dtype=bool))
