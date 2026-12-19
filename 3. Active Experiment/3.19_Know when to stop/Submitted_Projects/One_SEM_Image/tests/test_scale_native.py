"""Tests for recording the same fixed acquisitions at two training resolutions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from controller import HIGH, LOW, SE
from scale_map import CELLS, SEEDS, Surface
from scale_native import additional_grids, measure, policies
from scale_replay import Records
from scale_score import score_one

if TYPE_CHECKING:
    from pathlib import Path


def test_paired_native_readings(tmp_path: Path) -> None:
    """Check labels, image charges and thresholding against an exact half-field example."""
    event = {
        "specimen": "test",
        "standard": True,
        "identifier": "case",
        "roi": "field",
        "sem": "instrument",
        "voltage": 5000,
        "crop_yxhw": [0, 0, 1024, 1024],
        "views": {
            LOW: {"file_id": 1, "dwell_s": 0.3e-6},
            SE: {"file_id": 2, "dwell_s": 0.3e-6},
            HIGH: {"file_id": 3, "dwell_s": 10e-6},
        },
    }
    reference = np.zeros((1024, 1024), dtype=bool)
    reference[:, :512] = True
    log = Records(tmp_path)
    requests = []

    def load(roi: str, view: str) -> np.ndarray:
        """Reveal a token identifying the detector and dwell."""
        assert roi == "field"
        requests.append(view)
        return np.full((1024, 1024), [LOW, SE, HIGH].index(view), dtype=np.uint8)

    def predict(image: np.ndarray, grid: int, tile: int) -> Surface:
        """Fill three seed outputs with known probabilities, including an exact tie."""
        assert not image.flags.writeable
        assert tile == 0 or grid == 1024
        data = np.zeros((3, grid, grid), dtype=np.float32)
        if image[0, 0] == 0:
            data[0] = 0.75
            data[1:, :, : grid // 2] = 0.75
        elif image[0, 0] == 1:
            data[:, :, : grid // 2] = 0.25
            data[:, :, grid // 2 :] = 1.0
        return Surface.from_outputs(data, grid)

    for side in (512, 1024):
        measure(log, event, side, load, predict)
        expected = zip(
            policies(side),
            (0.5, 1.0, 0.5, 0.0, 0.5),
            (0.3, 0.6, 0.6, 10.3, 0.3),
            (1.0, 0.5, 0.0, 0.0, 1.0),
            strict=True,
        )
        for name, fraction, dwell, overlap in expected:
            rows = {r["seed"]: r for r in log.rows if r["policy"] == name}
            assert set(rows) == {0, *SEEDS}
            for r in rows.values():
                score_one(log.folder, r, event, reference)
                assert abs(r["cost_proxy"] / CELLS - dwell) < 1e-10
            assert rows[0]["prediction_fraction"] == fraction
            assert rows[0]["iou"] == overlap
        assert requests == [LOW, SE, LOW, HIGH]
        requests.clear()
        assert set(additional_grids(side).values()) == {
            (128, 0),
            (256, 0),
            (1024, 256),
            (1024, 512),
        }
        checks = [r for r in log.rows if r["policy"] in additional_grids(side)]
        assert len(checks) == 16
        assert all(r["requested"] == [LOW] for r in checks)
    assert len(log.rows) == 72
