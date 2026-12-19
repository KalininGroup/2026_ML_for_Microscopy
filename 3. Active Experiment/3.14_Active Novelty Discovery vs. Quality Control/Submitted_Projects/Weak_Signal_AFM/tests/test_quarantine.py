"""Regression and acquisition invariance for the optional stricter rollback."""

import csv
from pathlib import Path

import numpy as np
import pytest
from quarantine import LastPassGuard
from transfer import DriftGuard
from novelty import run_checked


@pytest.mark.parametrize(
    "ratios,boundary",
    [
        ([0.7, 0.4], 2),
        ([0.7, 0.8, 0.4], 2),
        ([0.7, 0.95, 0.4], 7),
        ([0.95, 0.7, 0.4], 4),
    ],
)
def test_last_passing_checkpoint(ratios, boundary):
    guard = LastPassGuard(interval=1, watch_interval=1)
    values, roles, used = [0.0, 0.0], ["seed", "seed"], [True, True]
    for ratio in ratios:
        values.append(0.0)
        roles.append("chosen")
        used.append(True)

        def read(index):
            values.append(values[index] + np.log10(ratio))
            roles.append("reference")
            used.append(False)
            return values[-1]

        stop = guard.poll(values, roles, used, 20, read)
        if not stop:
            assert guard.last_good == len(values)
    assert stop and guard.last_good == boundary


def test_no_rollback_without_enough_reference_budget():
    guard = LastPassGuard(interval=1, watch_interval=1)
    assert not guard.poll([0.0] * 3, ["seed", "seed", "chosen"], [True] * 3, 1, None)
    assert guard.last_good == 2 and guard.checks == []


def test_42040_warning_does_not_validate_bad_readings(monkeypatch):
    pytest.importorskip("mexpsimu")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.same_reading import Trial, setup, data

    img, spectra, v, _ = data()
    band = (v >= 1.0) & (v <= 1.25)
    seed = 42040
    target = setup(seed, "random")

    def run(guard):
        twin = Trial(img, spectra, v, seed, "tip", target, 0.35, 0.12, 2)

        def prop(y):
            return float(np.log10(max(y[band].mean(), 1.0e-13)))

        return run_checked(twin, prop, "random", seed=seed, guard=guard)

    old, new = DriftGuard(), LastPassGuard()
    a, b = run(old), run(new)
    assert old.checks == new.checks
    assert new.warning == 30 and new.alarm == 35 and new.last_good == 10
    np.testing.assert_array_equal(a.measured, b.measured)
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.used[:10], b.used[:10])
    assert a.decisions[10] == "novelty" and a.used[10:].sum() == 18
    assert b.decisions[10] == "quarantine" and not b.used[10:].any()


def test_cost_of_consecutive_warnings():
    with (Path(__file__).resolve().parents[1] / "results" / "rollback.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 800
    for case, totals in {
        "control": (0, 0, 0),
        "step": (14, 0, 32),
        "mixed": (30, 17, 19),
        "ramp": (358, 75, 465),
    }.items():
        group = [r for r in rows if r["case"] == case]
        assert {int(r["seed"]) for r in group} == set(range(43000, 43200))
        assert all(int(r["weak_before"]) >= int(r["weak_after"]) for r in group)
        assert all(r["stop"] or r["removed"] == "0" for r in group)
        assert (
            tuple(
                sum(int(r[k]) for r in group)
                for k in ("weak_before", "weak_after", "clean_lost")
            )
            == totals
        )
