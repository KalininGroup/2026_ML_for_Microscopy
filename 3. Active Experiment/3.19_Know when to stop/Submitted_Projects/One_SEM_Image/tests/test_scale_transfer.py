"""Protect the transfer study from identity, pricing and aggregation errors."""

import itertools
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import scale_forecast as f
import scale_transfer as t
import scale_transport_score as s
from common import SAMPLES

Row = dict[str, Any]


def inventory() -> list[Row]:
    """Two complete settings on four types, paired within each of three specimens."""
    return [
        {
            "roi": name + "_" + tag,
            "identifier": str(k) + name + "_" + tag,
            "sem": "scope",
            "voltage": k,
            "specimen": name,
            "standard": k == 1,
            "views": {
                v: {"dwell_s": d / 1e6}
                for v, d in (("bse_low", 0.3), ("se_low", 0.3), ("bse_high", 10))
            },
        }
        for k, name, tag in itertools.product((1, 2), SAMPLES, ("an", "av", "bn", "bv"))
    ]


def library() -> list[f.Donor]:
    """An acquisition shift which affects both donor specimens equally."""
    return [
        f.Donor(
            "1" if e["specimen"] == SAMPLES[0] else "0",
            e,
            Fraction(e["voltage"], 4),
            {"low": float(1 if e["standard"] else 5), "both": 2.0, "long": 1.8},
        )
        for e in inventory()
        if e["specimen"] != SAMPLES[2]
    ]


def test_variance_bound_and_invariance() -> None:
    """Compare direct centred residuals with integer accumulation on the native grid."""
    rng = np.random.default_rng(815)
    image = rng.integers(0, 100, size=(1024, 1024), dtype=np.uint8)
    base = image.reshape(512, 2, 512, 2).mean((1, 3))
    residual = base - base.reshape(256, 2, 256, 2).mean((1, 3)).repeat(2, 0).repeat(2, 1)
    assert f.variation(image) == pytest.approx(np.mean(residual**2) / np.var(base), abs=1e-14)
    assert f.variation(image) == f.variation(2 * image + 5)
    assert f.variation(np.zeros_like(image)) is None
    assert f.variation(image[::4, ::4].repeat(4, 0).repeat(4, 1)) == 0
    stripes = np.tile(np.array([0, 0, 1, 1], np.uint8), (1024, 256))
    assert f.variation(stripes) == 1


def test_mixed_coverage() -> None:
    """Availability in just two blocks does not establish a matched comparison."""
    series = inventory()
    assert len(f.supported(series[:-1])) == 21
    with pytest.raises(ValueError, match="Repeated"):
        f.supported([*series, series[0]])


@pytest.mark.parametrize("fold", ["2", "0", "01", "12"])
def test_disallowed_training(fold: str) -> None:
    """An out-of-fold singleton or a two-specimen model contaminates the forecast."""
    rows = library()
    r = rows[0]
    rows[0] = f.Donor(fold, r.episode, r.signal, r.loss)
    with pytest.raises(ValueError, match="Inadmissible"):
        f.training_fields("01", rows)


def test_wrong_outcome_library() -> None:
    """Target outcomes of any kind must never be in a calibration block."""
    with pytest.raises(ValueError, match="Inadmissible"):
        f.training_fields("12", library())
    with pytest.raises(ValueError, match="Inadmissible"):
        f.training_fields("01", [*library(), library()[0]])
    with pytest.raises(ValueError, match="eight training"):
        f.training_fields("01", library()[1:])


def test_equal_trace_and_price() -> None:
    """An unbalanced number of exposures must not change the weight of an annotation."""
    rows = library()
    data = f.training_fields("01", rows[:-1])
    fit, ids = f.one_image(data, None, "pooled")
    assert len(ids) == 15
    assert fit["low"] == (7 * 3 + 1) / 8
    costs = f.invoice(inventory()[0])
    assert f.choose(fit, costs) == "both"
    assert f.choose(dict.fromkeys(f.ROUTES, 0.0), dict.fromkeys(f.ROUTES, 1.0)) == "low"
    with pytest.raises(ValueError, match="Invalid"):
        f.choose({**fit, "low": float("nan")}, costs)
    with pytest.raises(ValueError, match="Invalid"):
        f.choose(fit, {**costs, "both": -1.0})


def test_nearest_signal_and_tie_break() -> None:
    """The same order must be recovered after reordering the source rows."""
    data = f.training_fields("01", list(reversed(library())))
    low, used = f.one_image(data, Fraction(3, 8), "nearest")
    assert len(used) == 8
    assert all(x.startswith("1") for x in used)
    assert low["low"] == 1.0
    high, used = f.one_image(data, Fraction(1, 2), "nearest")
    assert high["low"] == 5.0
    assert f.one_image(data, None, "nearest") == f.one_image(data, None, "pooled")


def test_use_only_scheduled_information() -> None:
    """No acquisition, label, predicted outcome or future summary enters the scheduler."""
    series = inventory()
    data = f.training_fields("01", library())
    signals: t.Signal = {e["identifier"]: Fraction(1, 4) for e in series}
    actions, usage = t.decide("01", series, signals, data)
    assert len(actions) == 40
    assert len(usage) == 28
    assert all(a["specimen"] == SAMPLES[2] for a in actions)
    assert all(SAMPLES[2] not in src["donors"] for src in usage)
    assert all(a["option"] == "low" for a in actions if a["rule"] in {"nearest", "starter"})
    assert all(a["option"] == "both" for a in actions if a["rule"] == "pooled")
    assert all(
        a["option"] == "both" for a in actions if a["rule"] == "setting" and a["voltage"] == 2
    )
    assert all(
        a["option"] == "low" for a in actions if a["rule"] == "setting" and a["voltage"] == 1
    )


def test_substitute_instrument_only() -> None:
    """A missing setting cannot silently cause a fallback to an unrelated panel."""
    fields = f.training_fields("01", library())
    shared = {x["identifier"] for x in inventory()}
    with pytest.raises(ValueError, match="Missing matching"):
        f.instrument(fields, ("other", 1), {"an"}, shared, pooled=False)
    got, u = f.instrument(fields, ("scope", 1), {"an", "bn"}, shared, pooled=True)
    assert len(u) == 4
    assert got["low"] == 5.0


def test_exact_cost_and_action_placements() -> None:
    """Two of four fields share the extra charge. A third has a different price."""
    rows = [{"case": str(i), "option": "both" if i == 0 else "low"} for i in range(4)]
    lookup = {
        (str(i), v): {"exact": Fraction(3 + (0 if v == "low" else (5 if i >= 2 else 3)), 10)}
        for i, v in itertools.product(range(4), f.ROUTES)
    }
    assert s.priced_placements(rows, lookup) == [
        ("both", "low", "low", "low"),
        ("low", "both", "low", "low"),
    ]


def test_price_exact_on_unequal_nanolab_base_dwell() -> None:
    """Moving a ten-microsecond exposure always preserves the sum, bitwise or otherwise."""
    rows = [{"case": str(i), "option": "long" if i == 0 else "low"} for i in range(4)]
    episodes = inventory()[:4]
    for i, e in enumerate(episodes):
        e["views"]["bse_low"]["dwell_s"] = (0.3, 0.5)[i % 2] / 1e6
    lookup = {
        (str(i), v): {"exact": s.exact_dwell(e, v)}
        for i, e in enumerate(episodes)
        for v in f.ROUTES
    }
    assert len(s.priced_placements(rows, lookup)) == 4


def test_panel_and_field_denominators_differ() -> None:
    """Three rows from two fields can have distinct macro means and raw miss totals."""
    rows = [
        {
            "design": "individual",
            "population": "stress",
            "rule": "nearest",
            "roi": "ab"[i == 2],
            "specimen": "x",
            "sem": "y",
            "voltage": i > 0,
            "placement_count": 1,
            "option": "low",
            **{v: float(i == 2) for k in s.METRICS for v in (k, "uniform_" + k)},
        }
        for i in range(3)
    ]
    result = s.summarise(rows, "x")
    assert result["error"] == 0.5
    assert result["wrong"] == 1
    assert s.summarise([{**x, "design": "panel"} for x in rows], "x")["error"] == 0.25
