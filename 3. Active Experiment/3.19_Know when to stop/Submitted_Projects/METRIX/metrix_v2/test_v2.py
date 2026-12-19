"""Fast tests for METRIX-v2 (run after metrix_v2/run_v2.py has produced results/)."""

import csv
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from metrix_v2 import (AccessViolation, GuardedStore, PairOnlyStore, fuse,  # noqa: E402
                       guarded_labels)


def test_guard_raises_on_held_out_label():
    labels = guarded_labels(lambda roi: f"label:{roi}", {"HELD_1"})
    assert labels("TRAIN_1") == "label:TRAIN_1"
    with pytest.raises(AccessViolation):
        labels("HELD_1")


def test_guard_raises_on_held_out_image_and_unacquired_view():
    store = GuardedStore(lambda roi, view: (roi, view), {"HELD_1"})
    with pytest.raises(AccessViolation):
        store("HELD_1", "bse_low")
    pair = PairOnlyStore(lambda roi, view: (roi, view))
    assert pair("X", "se_low") == ("X", "se_low")
    with pytest.raises(AccessViolation):
        pair("X", "bse_high")


def test_fuse_half_is_v1_pair_mean():
    ev = {"low_pred": 0.2, "se_pred": 0.6}
    assert fuse(ev, 0.5) == pytest.approx(0.4)


def test_w05_reproduces_frozen_metrix_pair():
    rows = HERE / "results" / "v2_rows.csv"
    if not rows.exists():
        pytest.skip("run metrix_v2/run_v2.py first")
    frozen = {}
    with (ROOT / "results/v1_outer/rows.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["policy"] == "METRIX_pair":
                frozen[r["roi"]] = float(r["prediction_fraction"])
    v2 = {}
    with rows.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["policy"] == "V2a":
                v2[r["roi"]] = 0.5 * float(r["low_pred"]) + 0.5 * float(r["se_pred"])
    assert set(v2) == set(frozen) and len(v2) == 12
    assert max(abs(v2[k] - frozen[k]) for k in frozen) < 1e-9
