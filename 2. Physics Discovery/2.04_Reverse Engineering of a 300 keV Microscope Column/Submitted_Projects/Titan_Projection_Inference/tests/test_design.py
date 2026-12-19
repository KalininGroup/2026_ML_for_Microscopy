from __future__ import annotations

import json

import pytest

from design import (
    LENSES_ALL,
    analysis_summary,
    build_plan,
    fisher_commands,
    load_reference_analysis,
    prepare_setting,
    reference_design,
    reference_verdicts,
    validate_plan,
)
from mlm3.column_oracle.identifiability import default_design


class FakeColumn:
    """Public-command fake used to verify histories without acquiring images."""

    def __init__(self):
        self.lens = {name: 1.0 for name in LENSES_ALL}
        self.lens_dir = {name: 1 for name in LENSES_ALL}
        self.deflectors = {}

    def set_lens(self, name, value):
        if value > self.lens[name]:
            self.lens_dir[name] = 1
        elif value < self.lens[name]:
            self.lens_dir[name] = -1
        self.lens[name] = value

    def set_deflector(self, name, x, y):
        self.deflectors[name] = (x, y)

    def reset(self):
        for name in LENSES_ALL:
            self.set_lens(name, 1.0)


@pytest.mark.parametrize("level,rich,count", [
    ("L1", False, 13), ("L1", True, 37),
    ("L2", False, 23), ("L2", True, 69),
    ("L3", False, 29), ("L3", True, 87),
])
def test_reference_design_is_exact(level, rich, count):
    design = reference_design(level, rich)
    assert design == default_design(level, rich=rich)
    assert len(design) == count
    plan = build_plan(level, rich=rich)
    assert fisher_commands(plan) == design
    assert plan["n_settings"] == plan["n_acquisitions"] == count


def test_reference_analysis_verdict_counts():
    expected = {
        "L1": {"well": 18},
        "L2": {"well": 31, "coarse": 2},
        "L3": {"well": 37, "coarse": 10, "not": 5},
    }
    for level, verdicts in expected.items():
        summary = analysis_summary(load_reference_analysis(level))
        assert summary["verdicts"] == verdicts
        assert reference_verdicts(level) == {
            row["parameter"]: row["verdict"] for row in load_reference_analysis(level)["rows"]
        }


def test_optional_acquisitions_are_counted_separately():
    plan = build_plan("L1", specimen_out=True, ht_probe=True)
    assert plan["n_reference_settings"] == 37
    assert plan["n_acquisitions"] == 37 + 37 + 2
    nominal = plan["settings"][0]
    assert [shot["ht_offset_V"] for shot in nominal["acquisitions"]] == [0.0, 0.0, -20.0, 20.0]
    assert nominal["acquisitions"][1]["specimen"] is False


def test_hysteresis_pairs_control_all_lens_directions():
    plan = build_plan("L3", hysteresis_pairs=True)
    probes = [s for s in plan["settings"] if s["kind"] == "hysteresis_probe"]
    assert len(probes) == 18
    assert plan["n_settings"] == plan["n_acquisitions"] == 87 + 18

    column = FakeColumn()
    for setting in probes:
        prepare_setting(column, setting)
        target = setting["metadata"]["target_lens"]
        expected = setting["metadata"]["final_direction"]
        assert column.lens[target] == 1.0
        assert column.lens_dir[target] == expected
        for other in LENSES_ALL:
            if other != target:
                assert column.lens_dir[other] == 1


def test_prepare_reference_setting_uses_only_commands():
    plan = build_plan("L2")
    column = FakeColumn()
    setting = next(s for s in plan["settings"] if s["commands"]["deflector"])
    prepare_setting(column, setting)
    for name, value in setting["commands"]["lens"].items():
        assert column.lens[name] == value
    for name, value in setting["commands"]["deflector"].items():
        assert column.deflectors[name] == tuple(value)


def test_plan_is_json_serialisable_and_validates_ranges(tmp_path):
    plan = build_plan("L1")
    text = json.dumps(plan)
    validate_plan(json.loads(text))
    plan["settings"][0]["acquisitions"][0]["ht_offset_V"] = 21
    with pytest.raises(ValueError, match="HT offset"):
        validate_plan(plan)


def test_invalid_options_are_rejected():
    with pytest.raises(ValueError, match="only apply to L3"):
        build_plan("L1", hysteresis_pairs=True)
    with pytest.raises(ValueError, match="exposure_s"):
        build_plan("L1", exposure_s=0)
    with pytest.raises(ValueError, match="binning"):
        build_plan("L1", binning=3)
