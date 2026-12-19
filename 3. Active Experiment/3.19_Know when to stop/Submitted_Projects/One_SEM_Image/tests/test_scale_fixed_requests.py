"""Substituting a reporting grid must preserve the identity and price of every request."""

from __future__ import annotations

from itertools import product

import pytest
from scale_fixed_requests import omissions, pooling, same_images
from scale_long_readout import performance
from scale_map import CELLS


def example(*, buy: bool) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """One correct short reading, one incorrect replacement at twice the cost."""
    field = {"case": "field", "roi": "A", "sem": "M", "specimen": "S", "voltage": "5000"}
    request = {
        **field,
        "image_ids": "1;2" if buy else "1",
        "buy": str(buy),
        "initial_us": "0.5",
        "extra_us": "0.5",
    }
    short = {
        **field,
        "policy": "low_1024",
        "image_ids": "1",
        "cost_proxy": str(CELLS / 2),
        "error_pp": "5",
        "iou": "0.85",
    }
    other = {
        **field,
        "policy": "se_only_1024",
        "image_ids": "1;2",
        "cost_proxy": str(CELLS),
        "error_pp": "6",
        "iou": "0.9",
    }
    return request, short, other


def test_frozen_purchase_can_hurt() -> None:
    """A paid image that raises overlap may cause a miss. It stays in the invoice."""
    first = same_images(*example(buy=True))
    request, a, b = example(buy=False)
    second = same_images(request, a, {**b, "error_pp": "0"})
    second.update(roi="B", case="other")
    out = performance([first, second], starter=True, match_kind=False)
    assert out["buys"] == 1
    assert out["dwell_sum"] == 1.5
    assert out["spoiled"] == out["wrong"] == 1
    assert out["mae"] == 5.5
    assert out["uniform_wrong"] == 0.5
    assert out["uniform"] == 4.0
    assert out["placements"] == 2


@pytest.mark.parametrize(
    ("key", "value"), [("image_ids", "1;4"), ("case", "different"), ("cost_proxy", "0")]
)
def test_changed_exposure(key: str, value: str) -> None:
    """Block a swapped image, changed field or missing charge."""
    request, a, b = example(buy=True)
    with pytest.raises(ValueError, match=r"Changed|Mixed"):
        same_images(request, a, {**b, key: value})


def test_omissions() -> None:
    """A setting omitted from one field must change the remaining field weights."""
    rows = [
        {
            "specimen": s,
            "roi": s + "_" + i,
            "sem": "M",
            "voltage": v,
            "error_pp": str(9 if s == "A" else 0),
        }
        for s, i, v in product("AB", "12", ("5", "20"))
        if not (s == "A" and v == "5")
    ]
    full = omissions(rows, starter=False)
    assert len(full) == 9
    assert full[0]["mae"] == 4.5
    assert full[0]["wrong"] == 2
    assert next(t["mae"] for t in full if t["excluded"] == "M/20") == 0
    fields = [r for r in rows if r["voltage"] == "20"]
    normal = omissions(fields, starter=True)
    assert next(t["mae"] for t in normal if t["excluded"] == "A_1") == 4.5
    assert next(t["mae"] for t in full if t["excluded"] == "A_1") == 3.0
    assert not any(t["omit"] == "setting" for t in normal)


def test_probability_pooling_is_not_a_mean_of_areas() -> None:
    """Keep signed areas, absolute errors, exact ties and member ordering distinct."""

    def predictions(name: str, values: list[int]) -> list[dict[str, str]]:
        """Create a pooled prediction followed by the three individual predictions."""
        return [
            {
                "cohort": "starter",
                "case": "A",
                "seed": str(seed),
                "policy": name,
                "signed_pp": str(x),
                "error_pp": str(abs(x)),
                "iou": "0.8",
            }
            for seed, x in zip([0, 1701, 1702, 1703], values, strict=True)
        ]

    before = predictions("low", [0, -6, 8, 1])
    after = predictions("both", [2, -3, 5, -1])
    row = pooling(before, after)
    assert row["mean_first_pp"] == 1
    assert row["mean_final_pp"] == pytest.approx(1 / 3)
    assert row["pooled_first_pp"] == 0
    assert row["pooled_final_pp"] == 2
    assert (row["better_area"], row["worse_area"], row["better_iou"]) == (2, 0, 0)
    with pytest.raises(ValueError, match="Paired fits"):
        pooling(before, after[::-1])
