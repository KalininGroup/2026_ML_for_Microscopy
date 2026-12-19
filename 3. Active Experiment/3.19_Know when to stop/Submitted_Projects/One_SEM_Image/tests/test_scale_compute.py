"""Software timing and exposure units must stay distinct in the challenge summary."""

import math
from pathlib import Path
from typing import Any

import pytest
import scale_compute as calc
from controller import HIGH, LOW, SE
from scale_map import CONFIG, SEEDS, routes


def _fits() -> list[dict[str, Any]]:
    """Construct a full synthetic schedule of training counts and costs."""
    return [
        {
            "side": t,
            "train": f,
            "seed": seed,
            "images": len(f) * 16,
            "pixels_per_update": 8 * t * t,
            "seconds": seed - 1700,
            "peak_bytes": 3 * (2**30),
            "device": "test",
        }
        for f in CONFIG["folds"] + CONFIG["calibration_folds"]
        for t in (CONFIG["train_sides"] if len(f) == 2 else [256])
        for seed in SEEDS
    ]


def _samples() -> list[dict[str, Any]]:
    """Construct timing examples with both starter and additional observations."""
    result: list[dict[str, Any]] = []
    for f in CONFIG["folds"]:
        for n in range(4):
            for t, g, b in routes():
                views = (LOW, SE, HIGH) if t == g and b == 0 else (LOW,)
                result.extend(
                    {
                        "starter": "True",
                        "fold": f,
                        "case": f"{f}-{n}",
                        "train": str(t),
                        "grid": str(g),
                        "tile": str(b),
                        "view": v,
                        "milliseconds": str((g / 128) + n),
                    }
                    for v in views
                )
    return [*result, {"starter": "False"}, {"starter": "True", "fold": "1"}]


def test_exported_bank_verifies_complete_timings(tmp_path: Path) -> None:
    """The compact export still needs timings for all 1,110 maps."""
    reduced = tmp_path / "complete.json"
    full = tmp_path / "full-bank-manifest.json"
    full.write_text('{"count":1110}', encoding="utf-8")
    reduced.write_bytes(full.read_bytes())
    assert calc.timing_source(tmp_path) == {"count": 1110}
    reduced.write_text(
        '{"count":204,"full_bank_sha256":"' + calc.sha(full) + '"}', encoding="utf-8"
    )
    assert calc.timing_source(tmp_path) == {"count": 1110}
    full.write_text('{"count":204}', encoding="utf-8")
    with pytest.raises(ValueError, match="timing history"):
        calc.timing_source(tmp_path)


def test_calibrators_stay_separate() -> None:
    """Check all three grids and the smaller risk fits individually."""
    fits = _fits()
    report = calc.training(fits)
    assert [r["fits"] for r in report] == [9] * 4
    assert [r["role"] for r in report] == ["outer"] * 3 + ["calibration"]
    assert report[2]["seconds_total"] == 18
    assert report[0]["peak_allocated_gib_max"] == 3
    assert report[1]["seconds_median"] == 2
    assert report[1]["megapixels_per_fit"] * 4 == report[2]["megapixels_per_fit"]
    fits[0]["train"] = fits[0]["train"][0]
    with pytest.raises(ValueError, match="Training side"):
        calc.training(fits)


def test_timing_and_cost_remain_distinct() -> None:
    """Validate paired time sums and single-image reuse."""
    grids, schedules = calc.stages(_samples())
    assert len(grids) == 18
    assert len(schedules) == 11
    index = {r["policy"]: r for r in schedules}
    assert index["both_256"]["median_map_ms"] == 7
    assert index["locate_512"]["median_map_ms"] == 9
    assert index["locate_512"]["distinct_views"] == 1
    assert index["locate_512"]["forward_calls"] == 6
    assert index["long_128"]["distinct_views"] == 2
    assert index["long_128"]["processed_views"] == 1
    assert index["long_128"]["forward_calls"] == 3
    assert {r["forward_calls_per_image"] for r in grids if r["tile_side"] == 256} == {48}


def test_missing_or_untrustworthy_measurement() -> None:
    """Reject missing, repeated and non-finite times."""
    cells = _samples()
    with pytest.raises(ValueError, match="Duplicate"):
        calc.stages([cells[0], *cells])
    with pytest.raises(ValueError, match="Missing"):
        calc.stages(cells[1:])
    cells[0]["milliseconds"] = math.nan
    with pytest.raises(ValueError, match="Nonpositive"):
        calc.stages(cells)
