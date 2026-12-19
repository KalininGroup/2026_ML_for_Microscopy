"""The worked examples distinguish grids, training executions and paid acquisitions."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from notebooks.prepare_examples import masks, plans
from scale_native_score import additional_grids, policies

if TYPE_CHECKING:
    from pathlib import Path


def test_tutorial_matches_the_native_readouts() -> None:
    """A full-resolution model also has two separate predictions from native tiles."""
    paired = plans(starter=True, native=True)
    original = plans(starter=True)
    assert len(paired) == 18
    assert len(original) == 24
    for side in (512, 1024):
        assert set(policies(side)) | set(additional_grids(side)) <= set(paired)
        for tile in (256, 512):
            assert paired[f"train_{side}_grid_1024_tile_{tile}"] == (1024, ["bse_low"])


def test_tutorial_separates_the_matched_execution(tmp_path: Path) -> None:
    """Keep distinct masks at 512, and bill the first BSE image even for an SE report."""
    ledger = tmp_path / "predictions"
    (ledger / "masks").mkdir(parents=True)
    (ledger / "masks/m.bin").write_bytes(bytes(1024**2 // 8))
    event: dict[str, Any] = {
        "specimen": "a",
        "identifier": "case",
        "roi": "field",
        "matched": [],
        "maps": ["low_512"],
        "standard": True,
        "views": {
            name: {"file_id": n, "dwell_s": n * 1e-6}
            for n, name in enumerate(("bse_low", "se_low", "bse_high"), 1)
        },
    }
    rows = []
    for key, (_, views) in plans(starter=True, native=True).items():
        ids = [event["views"][v]["file_id"] for v in views]
        rows.append(
            {
                "policy": key,
                "case": "case",
                "seed": 0,
                "accepted": True,
                "specimen": "a",
                "roi": "field",
                "requested": views,
                "image_ids": ids,
                "cost_proxy": sum(ids) * 1024**2,
                "mask": "m",
                "prediction_fraction": 0.0,
            }
        )
    log = ledger / "decisions.json"
    log.write_text(json.dumps(rows), encoding="utf-8")
    outputs = {"case__low_512": np.ones((512, 512), dtype=bool)}
    masks(tmp_path, {"case": event}, outputs, native=True)
    assert outputs["case__low_512"].all()
    assert not outputs["case__matched_low_512"].any()
    assert outputs["case__matched_low_1024"].shape == (1024, 1024)
    assert event["maps"] == ["low_512"]
    assert len(event["matched"]) == 18

    next(item for item in rows if item["policy"] == "se_only_1024")["requested"] = ["se_low"]
    log.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="invoice"):
        masks(tmp_path, {"case": {**event, "matched": []}}, {}, native=True)
