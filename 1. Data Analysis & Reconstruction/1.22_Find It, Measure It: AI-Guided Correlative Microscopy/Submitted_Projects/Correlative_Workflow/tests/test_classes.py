from pathlib import Path

import numpy as np
import pytest

from find_it_measure_it.classes import (
    D_THRESHOLD,
    CASE_F_VALIDATION,
    CASE_F_VALIDATION_90,
    two_classes,
    fit_mixture,
    class_rule,
    ashman_separation,
)
from find_it_measure_it.ingestion import load
from find_it_measure_it.core import Channel
from find_it_measure_it.sensors.eds import WINDOWS_KEV, window_counts
from synthetic_cases import CASES, generate


def case_f_lines(path: Path) -> dict[str, dict[str, str]]:
    """Case -> {key: value}, from lines "case: key value; key value; ..." of a recorded output of case f."""
    recorded = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        case, _, remainder = line.strip().partition(": ")
        if case in CASES:
            recorded[case] = dict(c.rsplit(" ", 1) for c in remainder.split("; "))
    return recorded


def pct(v: str) -> int:
    return int(v.rstrip("%"))


def test_mixture_sorts_and_measures_D():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(3.0, 1.0, 40_000), rng.normal(0.0, 1.0, 60_000)]
    m = fit_mixture(x)
    assert (
        m.converged and m.mu == pytest.approx([0.0, 3.0], abs=0.03) and m.weight == pytest.approx([0.6, 0.4], abs=0.01)
    )
    assert m.D == pytest.approx(3.0, abs=0.05)
    rotation, D = two_classes(x)
    assert D == m.D and rotation[:40_000].mean() > 0.9 and rotation[40_000:].mean() < 0.1


def test_mixture_computes_d_by_ashman_separation():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = np.concatenate([rng.normal(0.0, 1.0, 400), rng.normal(rng.uniform(0, 5), rng.uniform(0.5, 2), 300)])
        m = fit_mixture(x)
        assert m.D == ashman_separation(m.mu, m.sd)  # bit for bit: the same calculation, one owner only
    assert ashman_separation((4.0, 0.0), (1.0, 1.0)) == ashman_separation((0.0, 4.0), (1.0, 1.0)) == pytest.approx(4.0)


def test_gaussian_gives_one_class():
    assert class_rule(np.random.default_rng(1).normal(size=50_000)) == 1


def test_half_open_window():
    cube = Channel(
        "c",
        np.ones((2, 2, 4)),
        np.ones((2, 2), bool),
        (1.0, 1.0),
        "counts",
        {},
        np.array([1.0, 1.5, 2.0, 2.5]),
    )
    assert (window_counts(cube, 1.5, 2.5) == 2).all()


def test_brass_D(data):
    cube = load("brass", data).channels["eds_cube"]
    cu, zn = (window_counts(cube, *WINDOWS_KEV[k]) for k in ("Cu K", "Zn K"))
    assert fit_mixture((zn / (cu + zn)).ravel()).D == pytest.approx(3.36, abs=0.005)


def test_validation_text_is_the_recorded_one():
    # The text goes to the ledger; the recorded output is the source, and the slow test reproduces it from the code.
    recorded = case_f_lines(Path("studies/outputs/case_classes.txt"))
    single = {pct(recorded[c]["Ashman D > 2"]) for c in CASES if c.startswith("1 class")}
    rendered = pct(recorded["2 classes, d' = 3, one skewed"]["Ashman D > 2"])
    assert single == {0} and "never split" in CASE_F_VALIDATION and "256 × 256 points (0% of seeds" in CASE_F_VALIDATION
    assert f"for only {rendered}% of seeds" in CASE_F_VALIDATION
    n90 = case_f_lines(Path("studies/outputs/case_classes_n90.txt"))
    unknown_keys = ["1 class, Gaussian", "2 classes, d' = 1"]
    assert [pct(n90[c]["Ashman D > 2"]) for c in unknown_keys] == [10, 10] and "10%" in CASE_F_VALIDATION_90
    assert all(n90[c]["Ashman D > 2"] == "0%" for c in ("1 class, skewed", "1 class, heavy tail"))
    major = max(float(n90[c]["maximum smaller-component weight in splits"]) for c in unknown_keys)
    true_labels = [c for c in CASES if c.startswith("2 classes") and c != "2 classes, d' = 1"]
    minor = min(float(n90[c]["minimum smaller-component weight in splits"]) for c in true_labels)
    assert f"{100 * major:.1f}% of the weight or less" in CASE_F_VALIDATION_90
    assert f"{100 * minor:.0f}% of the weight or more" in CASE_F_VALIDATION_90


@pytest.mark.slow
def test_reproduces_case_f():
    recorded = case_f_lines(Path("studies/outputs/case_classes.txt"))
    for case in CASES:
        Ds = np.array([fit_mixture(generate(np.random.default_rng(s), case)).D for s in range(20)])
        assert (round(100 * np.mean(Ds > D_THRESHOLD)), f"{np.median(Ds):.2f}") == (
            pct(recorded[case]["Ashman D > 2"]),
            recorded[case]["D"],
        )
