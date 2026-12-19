"""Falsification checks for price, mask and paired grid accounting."""

from __future__ import annotations

import hashlib
import itertools
from typing import Any

import numpy as np
import pytest
import scale_slot_contrast as contrast
import scale_slot_data as sd
import scale_slot_score as score
import scale_slots as sl
from common import SAMPLES
from scale_map import digest_mask, restore


def test_rebuild_bool() -> None:
    """The paired score reports area and overlap from exactly the same hard mask."""
    coarse = np.eye(256, dtype=bool)
    raw = np.packbits(coarse)
    reference = restore(coarse)
    receipt = {
        "grid_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "mask": digest_mask(reference),
    }
    reference[:4, 0:4] = False
    reference[-4:, 0:4] = True
    result = score.mask_metrics(raw, 256, receipt, reference)
    assert result["pixels"] == result["traced"] == 4096
    assert result["fp"] == result["fn"] == 16
    assert result["error_pp"] == 0
    assert result["iou"] == 4080 / 4112
    raw[-1] ^= 1
    with pytest.raises(ValueError, match="packed"):
        score.mask_metrics(raw, 256, receipt, reference)


def test_invoice() -> None:
    """A long purchase cannot omit its initial frame or use another field's bill."""
    e = sd.population()[0]
    item: dict[str, Any] = {
        "action": "long",
        "fold": sd.fold(e),
        "image_ids": ";".join(str(e["views"][v]["file_id"]) for v in sd.ROUTES["long"]),
        "requested": "bse_low;bse_high",
        "cost_proxy": float(sd.price(e, "long")) * 1024**2,
    }
    assert score.check_bill(item, e) == float(sd.price(e, "long"))
    for key, bad in (
        ("cost_proxy", item["cost_proxy"] - 1),
        ("requested", "bse_high"),
        ("image_ids", "22;23"),
        ("fold", "0"),
    ):
        with pytest.raises(ValueError, match="exposure"):
            score.check_bill({**item, key: bad}, e)


def test_weights() -> None:
    """Keep the per-condition count apart from the field-balanced mean."""
    entries = [
        {
            "roi": f,
            "case": str(i),
            "error_pp": v,
            "wrong": int(v > 5),
            "signed_pp": v,
            "iou": 0.1,
            "dwell": 1,
        }
        for i, (f, v) in enumerate((("a", 12), ("b", 0), ("b", 2)))
    ]
    result = score.score_group(entries)
    assert result["mae"] == 6.5
    assert result["wrong"] == 1
    assert result["miss_rate"] == 0.5
    with pytest.raises(ValueError, match="double count"):
        score.score_group(entries + entries[:1])


def matrix() -> contrast.Triple:
    """Build a positive interaction where one training arm still wins at both voltages."""
    table = {(5, 5): 3, (10, 5): 8, (20, 5): 10, (5, 20): 2, (10, 20): 2, (20, 20): 4}
    return {
        (a, v, route): {"mae": m if route == "low" else 4, "wrong": int(route == "low" and m > 5)}
        for (a, v), m in table.items()
        for route in sd.ROUTES
    }


def test_positive_not_crossover() -> None:
    """A difference-in-differences is weaker than a reversal."""
    results = contrast.contrasts(matrix())
    assert results["interaction"] == 5
    assert results["passes"]
    assert results["replaces_original_both"]
    assert not results["own_voltage"]
    assert results["reduction_in_se_gain"] == 5


def test_tolerance_failure() -> None:
    """An increase in the miss count fails even if the means are smaller."""
    t = matrix()
    t[5, 5, "low"]["wrong"] = 2
    r = contrast.contrasts(t)
    assert not r["passes"]
    assert r["mae_directions"]
    assert not r["replaces_original_both"]


def test_consistency() -> None:
    """Agreement of macro means does not establish agreement within each specimen."""
    rows = [
        {
            "group": "pair",
            "side": side,
            "seed": 0,
            "specimen": name,
            **contrast.contrasts(matrix()),
        }
        for side, name in itertools.product(sl.SIDES, (*SAMPLES, "macro"))
    ]
    assert contrast.verdict(rows)["consistent"]
    rows[0]["mae_directions"] = False
    assert contrast.verdict(rows)["both_grids"]
    assert not contrast.verdict(rows)["consistent"]
    with pytest.raises(ValueError, match="designated"):
        contrast.verdict(rows[1:])


def test_whole_analysis() -> None:
    """Synthetic predictions exercise every supported name, estimate, axis and exclusion."""
    cases = sd.population()
    ratings = matrix()
    data = {}
    for key in sd.expected_keys(cases):
        pool, side, case, action, seed = key
        field = next(e for e in cases if e["identifier"] == case)
        voltage = field["voltage"] // 1000
        mean = ratings[sd.LIBRARIES[pool] // 1000, voltage if voltage != 10 else 20, action]["mae"]
        issued = mean + ((side == 256) - (pool == "swap5") * 2 * (side == 256))
        data[key] = {
            "roi": field["roi"],
            "case": case,
            "error_pp": issued,
            "signed_pp": issued,
            "wrong": int(issued > 5),
            "iou": 0.9,
            "dwell": 0.2,
            "test_kv": voltage,
            "train_kv": sd.LIBRARIES[pool] // 1000,
            "side": side,
            "action": action,
            "seed": seed,
            "sem": field["sem"],
        }
    summary = score.summarise(data, sd.cohorts(cases))
    out = contrast.diagnostics(contrast.build_index(summary))
    assert {r["group"] for r in out} == {
        "pair",
        "source",
        "longmatch",
        *(f"{g}{i}" for i in range(3) for g in ("minus", "only", "common")),
    }
    assert contrast.verdict(out)["both_grids"]
    grids = contrast.grid_changes(summary)
    assert all(r["grid_reversed"] == (r["pool"] == "swap5") for r in grids)
    pairs = contrast.pair_effects(list(data.values()), sd.pairs(cases))
    contrast.check_effects(out, pairs)
    pairs[0]["interaction"] += 1
    with pytest.raises(ValueError, match="field weights"):
        contrast.check_effects(out, pairs)


def test_sealed_control_count() -> None:
    """Match the prior control inventory before direct inference."""
    assert len(score.controls()) == 1014
