"""How much better could the PTO map get if every artifact were caught?"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mexpsimu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pto_ceiling
from novelty import ArtifactTwin
from twin import ArrayTwin

SCAN = "PTO_BEPS_1d3um"


def published():
    with (ROOT / "results" / "transfer.csv").open(newline="") as f:
        return {(r["dataset"], r["seed"], r["method"]): r for r in csv.DictReader(f) if r["dataset"].startswith("PTO")}


@pytest.fixture(scope="module")
def seed_0():
    return {row["method"]: row for row in pto_ceiling.trial((SCAN, 0))}


def test_the_perfect_check_flags_exactly_the_added_artifacts():
    stream = ArtifactTwin(ArrayTwin(np.ones((8, 8)), np.ones((8, 8, 60)), np.linspace(0, 1, 60)), rate=0.5, seed=1)
    check = pto_ceiling.perfect_check(stream)
    flags = [check(stream.measure(r, c)) is not None for r in range(8) for c in range(8)]
    assert flags == [kind is not None for *_, kind in stream.log] and 0 < sum(flags) < 64


def test_the_perfect_check_catches_everything_and_costs_nothing(seed_0):
    row = seed_0["perfect check"]
    assert row["caught"] == row["injected"] > 0
    assert row["clean_reject"] == row["neighbours"] == 0 and row["measurements"] == 50
    assert seed_0["perfect check, neighbours"]["neighbours"] > 0
    assert seed_0["no artifacts"]["injected"] == 0


def test_known_methods_give_the_published_numbers(seed_0):
    for method, name in (("no checks", "plain"), ("cycle checks", "cyclic")):
        assert seed_0[method]["relative_rmse"] == pytest.approx(float(published()[SCAN, "0", name]["relative_rmse"]), rel=1e-3)


def test_an_artifact_moves_the_mapped_number_less_on_pto_than_on_cafm():
    assert pto_ceiling.artifact_shift(SCAN)["all"] < 1 < pto_ceiling.artifact_shift(pto_ceiling.CAFM)["all"]


def test_the_saved_runs_hold_the_published_ones_and_100_new_seeds():
    saved = {(r["dataset"], r["seed"], r["method"]): r for r in pto_ceiling.load()}
    assert len(saved) == 3 * 120 * len(pto_ceiling.METHODS)
    for (scan, seed, name), row in published().items():
        method = {"plain": "no checks", "cyclic": "cycle checks"}.get(name)
        if method:
            assert float(saved[scan, seed, method]["relative_rmse"]) == pytest.approx(float(row["relative_rmse"]), rel=1e-3)
