"""Falsify the count, cancellation, tiling and membership rules using tiny synthetic fields."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from common import PAPER, SAMPLES, dump, sha
from measure import key
from safetensors.torch import save_file
from scale_map import (
    BASE,
    CONFIG,
    FINE,
    MapBank,
    Surface,
    area_mask,
    difference,
    hard,
    interpolate,
    map_name,
    order,
    restore,
    routes,
)
from scale_predict import check_counter, predictions, requested
from torch.nn import functional as F

if TYPE_CHECKING:
    from pathlib import Path


class _Intensity(torch.nn.Module):
    """Image-local network with exactly known output and no context."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map one normalised intensity to two symmetric logits."""
        return torch.cat([-x, x], 1)


def test_ranked_count_exhaustive() -> None:
    """Compare every possible count against every subset of nine tied scores."""
    values = np.asarray([0.1, 0.2, 0.1, 0.2, 0.4, 0.6, 0.4, 0.7, 0.1]).reshape(3, 3)
    for k in range(10):
        picked = area_mask(values, k / 9)
        choices = list(itertools.combinations(range(values.size), k))
        best = max(choices, key=lambda q: math.fsum(values.flat[j] for j in q))
        assert tuple(np.flatnonzero(picked)) == best
    assert area_mask(np.ones((4, 4)), 2.5 / 16).sum() == 3
    with pytest.raises(ValueError, match="ranking"):
        area_mask(values, float("nan"))


@pytest.mark.parametrize("side", [4, 8, 16])
def test_interpolation_positions(side: int) -> None:
    """Check cell-centred alignment against an independent interpolation implementation."""
    val = np.random.default_rng(16).uniform(size=(4, 4))
    actual = interpolate(val, side)
    expected = F.interpolate(
        torch.from_numpy(val)[None, None], size=side, mode="bilinear", align_corners=False
    )
    np.testing.assert_allclose(actual, expected[0, 0].numpy(), atol=1e-14, rtol=0)
    assert abs(actual.mean() - val.mean()) < 1e-15


def test_cancellation_and_triangle_bound() -> None:
    """Changing every pixel can leave the area unchanged."""
    masks = np.asarray(list(itertools.product([False, True], repeat=4)), dtype=bool)
    for left, right in itertools.product(masks, repeat=2):
        result = difference(left, right)
        assert result["changed"] == 100 * (left != right).mean()
        assert result["net"] == 100 * abs(left.mean() - right.mean())
        assert result["net"] + result["cancelled_pp"] == result["changed"]
        for truth in np.arange(9) / 8:
            assert result["net"] / 2 <= 100 * max(
                abs(truth - left.mean()), abs(truth - right.mean())
            )


def test_grid_and_two_detector_thresholds() -> None:
    """Verify exact area conservation and averaging before thresholding."""
    p = np.asarray([[0.7, 0.3], [0.2, 0.5]], dtype=np.float32)
    assert np.array_equal(hard(p), restore(p >= 0.5))
    assert np.array_equal(hard(p, 1 - p), restore((p.astype(float) + (1 - p)) >= 1))
    with pytest.raises(ValueError, match="Mismatched"):
        hard(p, p[:1])
    with pytest.raises(ValueError, match="integral"):
        restore(p >= 0.5, side=3)


def test_native_tiling_offsets() -> None:
    """All tile schedules coincide with the full map for a pointwise model."""
    rng = np.random.default_rng(112)
    image = rng.integers(0, 256, (1024, 1024), dtype=np.uint8)
    nets = [_Intensity().eval() for _ in range(3)]
    result = predictions(nets, image, 1024, 0, "cpu")
    want = 1 / (1 + np.exp(-2 * image.astype(float) / 255))
    np.testing.assert_allclose(result[0], want, atol=1e-7)
    for tile in (256, 512):
        actual = predictions(nets, image, 1024, tile, "cpu")
        # A vectorised sigmoid can round a tile boundary value one float32 step differently.
        np.testing.assert_allclose(actual, result, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(actual >= 0.5, result >= 0.5)
    small = predictions(nets, image, 128, 0, "cpu")
    grid = image.reshape(128, 8, 128, 8).mean((1, 3))
    np.testing.assert_allclose(small[0], 1 / (1 + np.exp(-2 * grid / 255)), atol=1e-7)
    with pytest.raises(ValueError, match="valid sampling"):
        predictions(nets, image, 512, 256, "cpu")


def test_membership() -> None:
    """Only initial images supply alternative deployment sizes. Inner maps use one side."""
    episodes = [{"specimen": s, "standard": i == 0} for s in SAMPLES for i in range(2)]
    assert len(set(routes())) == 18
    for fold in CONFIG["folds"] + CONFIG["calibration_folds"]:
        for train in CONFIG["train_sides"]:
            rows = list(requested(episodes, fold, train, starter_only=False))
            assert all(e["specimen"] not in [SAMPLES[int(i)] for i in fold] for e, *_ in rows)
            assert all((side, tile) == (train, 0) for _, v, side, tile in rows if v != "bse_low")
            if len(fold) == 1:
                assert len(rows) == (8 if train == BASE else 0)
                assert all(e["standard"] and grid == BASE for e, _, grid, _ in rows)
            else:
                assert len(rows) == (11 if train in (BASE, FINE) else 8)


def test_batch_ties() -> None:
    """The lexicographic tie convention is independent of panel order."""
    rows = [{"roi": r, "net": v} for r, v in zip("dcab", [1.0, 2.0, 1.0, 0.0], strict=True)]
    assert order(rows, "net", 2) == ({"a", "c"}, True)
    assert order(list(reversed(rows)), "net", 2) == ({"a", "c"}, True)
    assert order(rows, "net", 0) == (set(), False)
    with pytest.raises(ValueError, match="ranking panel"):
        order(rows, "net", 5)


def test_bank_provenance(tmp_path: Path) -> None:
    """Reject hand-edited predictions, geometry changes and reidentification by filename."""
    image = np.zeros((1024, 1024), np.uint8)
    digest = key(image)
    name = map_name(digest, 128, 128, 0)
    probabilities = np.random.default_rng(30).random((3, 128, 128), dtype=np.float32)
    np.save(tmp_path / name, probabilities)
    row = {
        "image": digest,
        "train": 128,
        "grid": 128,
        "tile": 0,
        "sha256": sha(tmp_path / name),
        "fold": "01",
    }
    dump(
        tmp_path / "index.json",
        {
            "count": 1,
            "design": sha(PAPER / "configs/scale-v1.json"),
            "fold": "01",
            "entries": {name: row},
        },
    )
    bank = MapBank(tmp_path, "01")
    read = bank.get(image, 128, 128)
    assert 0 < read.area < 1
    assert not read.probability.flags.writeable
    assert np.array_equal(
        read.probability, probabilities.mean(0, dtype=np.float64).astype(np.float32)
    )
    with pytest.raises(ValueError, match="prediction cache"):
        MapBank(tmp_path, "02")
    with pytest.raises(ValueError, match="scale prediction"):
        bank.get(image, 128, 512)
    with pytest.raises(ValueError, match="scale prediction"):
        bank.get(image + 1, 128, 128)
    with pytest.raises(ValueError, match="per-fit"):
        Surface.from_outputs(probabilities[:-1], 128)
    (tmp_path / name).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="scale prediction"):
        MapBank(tmp_path, "01").get(image, 128, 128)


def test_decoder_counters(tmp_path: Path) -> None:
    """Detect an accidental second update during the backward pass."""
    values = {f"layer{i}.num_batches_tracked": torch.tensor(384) for i in range(8)}
    path = tmp_path / "weights.safetensors"
    save_file(values, path)
    assert check_counter(path) == 384
    values["layer0.num_batches_tracked"] = torch.tensor(768)
    save_file(values, path)
    with pytest.raises(ValueError, match="Decoder"):
        check_counter(path)
