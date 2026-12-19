"""Tests for the wire materials stage."""

import numpy as np
import pytest

from find_it_measure_it.config import load_config
from find_it_measure_it.pipeline import Context
from find_it_measure_it.ingestion import load
from find_it_measure_it.wire_materials import CLASSES, wire_classes, wire_materials_stage, wire_fractions


def test_fractions_sum_to_one(data):
    f = wire_fractions(load("wire", data))
    ok = np.isfinite(f[0])
    assert f.shape == (4, 1000, 1000) and int((~ok).sum()) == 97 and np.allclose(f[:, ok].sum(0), 1.0, atol=1e-3)


def test_maps_that_do_not_sum_to_one_are_rejected(data):
    scene = load("wire", data)
    scene.channels["eds_ta_60"].data = scene.channels["eds_ta_60"].data + 0.2
    with pytest.raises(ValueError):
        wire_fractions(scene)


def test_classes_by_majority_element(data):
    rotation, ledger = wire_classes(load("wire", data))
    v = rotation >= 0
    assert [np.mean(rotation[v] == i) for i in range(len(CLASSES))] == pytest.approx(
        [0.434, 0.501, 0.031, 0.003, 0.030],
        abs=0.002,
    )
    assert next(e for e in ledger if e.conclusion == "pixels without signal in the wire EDS").value == 97


def test_wire_stage_publishes_ledger_and_not_applicable(data, tmp_path):
    ctx = Context("wire", load_config("wire"), data, tmp_path)
    ctx.scene = load("wire", data)
    wire_materials_stage(ctx)
    mat = ctx.results["materials"]
    assert mat["not_applicable"] == {} and mat["ledger"] == wire_classes(ctx.scene)[1]


def test_wire_ledger(data):
    _, ledger = wire_classes(load("wire", data))
    r = next(e for e in ledger if e.conclusion == "Cu and Nb nearly complementary")
    assert r.value == pytest.approx(-0.89, abs=0.005)
    assert any(e.conclusion == "Nb₃Sn and Nb not separable" and e.value == "not separable" for e in ledger)
