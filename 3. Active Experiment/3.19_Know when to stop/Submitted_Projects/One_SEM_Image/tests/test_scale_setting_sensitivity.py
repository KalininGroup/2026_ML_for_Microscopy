"""Guard the effect of deleting one of several measurements of the same field."""

from __future__ import annotations

import pytest
from scale_setting_sensitivity import matched, removals


def test_omissions() -> None:
    """The repeated field retains its weight after an individual observation is removed."""
    fields = [("a", "M"), ("a", "N"), ("b", "M")]
    records = [
        {
            "case": f"{field}_{microscope}_{kv}",
            "roi": field,
            "sem": microscope,
            "kv": str(kv),
            "specimen": "A",
            "fold": "12",
            "image_ids": "5+6" if rule == "voltage" else "5",
            "rule": rule,
            "error": "10" if rule == "voltage" and field == "a" and kv == 20 else "1",
        }
        for field, microscope in fields
        for kv in (5, 20)
        for rule in ("voltage", "setting")
    ]
    effects = removals(matched(records))
    results = {r["omitted"]: r for r in effects}
    assert results[""]["gain_pp"] == 2.25
    assert results["a_M_20"]["gain_pp"] == 1.5
    assert results["a / M"]["gain_pp"] == 2.25
    assert results["a"]["gain_pp"] == 0
    assert results["a_M_20"]["voltage_misses"] == 1
    with pytest.raises(ValueError, match="Unmatched"):
        matched(records[:-1])
