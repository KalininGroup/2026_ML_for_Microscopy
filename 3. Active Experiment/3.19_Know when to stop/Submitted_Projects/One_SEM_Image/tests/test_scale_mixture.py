"""Check disjoint acquisition weights, incompatible metadata and a moving crossover."""

from typing import Any

import pytest
import scale_mixture as mix


def test_interior_tie_and_identical_order() -> None:
    """An interior crossing needs a reversal. Endpoint equality alone is insufficient."""
    assert mix.crossing(0.1, -0.4) == pytest.approx(0.8)
    assert mix.crossing(-0.2, 0.2) == pytest.approx(0.5)
    assert all(mix.crossing(x, y) is None for x, y in [(0, 1), (1, 3), (-2, -4), (0, 0)])


def test_controlled_exposures() -> None:
    """Four equally represented exposures include only one initial short BSE."""
    rows = []
    for source, others in [("initial", [5]), ("others", [2, 3, 7])]:
        for mae in others:
            rows.append({"source": source, "side": 512, "error_pp": 4.5})
            rows.append({"source": source, "side": 1024, "error_pp": float(mae)})
    changes = mix.comparison(rows)
    assert changes["differential_pp"] == 1
    assert changes["equal_error_share"] == 0.5
    assert changes["equal_mix_pp"] == -0.25


def _panel() -> list[dict[str, Any]]:
    """Construct a balanced panel of repeated regions."""
    return [
        {
            "roi": str(i % 12),
            "specimen": str(i % 3),
            "voltage": 5000 * (i // 12 + 1),
            "sem": "field",
            "views": {k: {"file_id": i * 4 + j} for j, k in enumerate(mix.VIEWS)},
        }
        for i in range(49)
    ]


def test_repeated_settings() -> None:
    """Use only the four complete groups and leave a single-field fifth setting out."""
    panel = mix.complete(_panel())
    assert set(panel) == set(range(192))


def test_unpaired_data_and_substitutions() -> None:
    """One unmatched setting, missing exposure, or duplicate acquisition invalidates the panel."""
    panel = _panel()
    with pytest.raises(ValueError, match="Incomplete"):
        mix.complete(panel[1:])
    panel[0]["views"]["bse_low"]["file_id"] = 4
    with pytest.raises(ValueError, match="Repeated"):
        mix.complete(panel)
    del panel[0]["views"]["bse_low"]
    with pytest.raises(ValueError, match="Missing matched"):
        mix.complete(panel)
