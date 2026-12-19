"""Check the published matched trials, the simulator and the browser data together."""

from collections import Counter
import base64
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from experiments import same_reading as match
from gain_review import estimated_log_gain


def read(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def demo():
    raw = (ROOT / "demo/index.html").read_text()
    data = json.JSONDecoder().raw_decode(raw.split("const data = ", 1)[1])[0]
    assert "<script src" not in raw and "fetch(" not in raw
    assert "__DEMO_DATA__" not in raw
    return data


@pytest.mark.parametrize(
    "seed,strategy",
    [(32400, "random"), (31400, "spread"), (32407, "random"), (32408, "random")],
)
def test_matched_examples(seed, strategy, demo):
    pytest.importorskip("mexpsimu")
    group = match.trial((seed, strategy))
    for r in group:
        if r["cause"] == "control":
            continue
        t = demo["runs"][str(seed)][r["cause"]]["traces"][r["method"]]
        assert t["decision"][10] == r["final_decision"]
        assert t["sites"][10] == [r["row"], r["col"]]
        assert len(t["sites"]) == r["calls"] <= 50
        assert len(t["prediction"]) == 1600
        assert t["stop"] == r["stop"]


def test_different_worlds_have_identical_initial_evidence(demo):
    assert len(demo["overview"]) == 50**2
    for trial in demo["runs"].values():
        for case in trial.values():
            assert case["curves"][:11] == trial["tip"]["curves"][:11]
            assert case["sites"] == trial["tip"]["sites"]
            assert len(case["curves"]) == 16
            assert all(len(curve) == 128 for curve in case["curves"])
    first = demo["runs"]["32400"]
    for key in first:
        x = first[key]
        assert (x["currents"][11] > 3 * x["currents"][10]) == (key == "one-off")
        assert all(
            (x["currents"][14 + i] < 0.5 * x["currents"][ref]) == (key == "tip")
            for i, ref in enumerate(x["refs"])
        )


def test_all_starts_count_and_refusal_to_leak_future_data():
    rows = read("experiments/same_reading.csv")
    assert len(rows) == 1600
    for strategy in ("random", "spread"):
        seeds = {r["seed"] for r in rows if r["strategy"] == strategy}
        assert len(seeds) == 100
        for seed in seeds:
            sample = [r for r in rows if r["seed"] == seed]
            assert len(sample) == 8 and len({(x["row"], x["col"]) for x in sample}) == 1
            assert (
                len({x["log_current"] for x in sample if x["cause"] != "control"}) == 1
            )
            for c in ("control", "one-off", "patch"):
                fixed, adaptive = [r for r in sample if r["cause"] == c]
                assert fixed["final_decision"] == adaptive["final_decision"]
                assert not adaptive["stop"] and not adaptive["warning"]

    def count(c, m, action):
        return sum(
            r["action"] == action for r in rows if r["cause"] == c and r["method"] == m
        )

    assert count("patch", "adaptive", "novelty") == 169
    assert count("one-off", "adaptive", "artifact") == 167
    assert count("tip", "local", "novelty") == 169
    assert count("tip", "adaptive", "stop") == 200
    assert all(
        r["kept_since_11"] == "0" and r["final_decision"] == "quarantine"
        for r in rows
        if r["stop"]
    )


def test_stress_failures_are_included():
    rows = read("experiments/stress.csv")
    assert len(rows) == 1000
    controls = [r for r in rows if r["cause"] == "control"]
    assert len(controls) == 100 and sum(bool(r["warning"]) for r in controls) == 10
    assert not any(r["stop"] for r in controls)
    for gain, expected in [
        (0.1, (78, 77, 100, 100, 0)),
        (0.35, (44, 39, 100, 100, 1)),
        (0.7, (13, 5, 92, 0, 13)),
    ]:
        patch, one, tip = (
            [r for r in rows if float(r["gain"]) == gain and r["cause"] == c]
            for c in ("patch", "one-off", "tip")
        )
        assert len(patch) == len(one) == len(tip) == 100
        assert (
            sum(r["final_decision"] == "novelty" for r in patch),
            sum(r["final_decision"] == "artifact" for r in one),
            sum(bool(r["warning"]) for r in tip),
            sum(bool(r["stop"]) for r in tip),
            sum(r["final_decision"] == "novelty" for r in tip),
        ) == expected


def test_gain_requires_warning_and_retains_prior_values():
    v = np.array([-9.0, -10.0, -10.0, -9.0, -10.0, -9.1, -9.2, -10.2, -9.0])
    roles = [
        "seed",
        "seed",
        "chosen",
        "reference",
        "chosen",
        "chosen",
        "reference",
        "reference",
        "chosen",
    ]
    checks = [(4, "scheduled", 0.0), (8, "residual", -0.2)]
    before = v.copy()

    def estimate(warning, alarm):
        return estimated_log_gain(v, roles, [0, 1], checks, warning, alarm)

    assert not estimate(None, None).any()
    assert not estimate(8, 8).any()
    np.testing.assert_allclose(
        estimate(8, None), [0, 0, 0, 0, -0.05, -0.1, -0.15, -0.2, -0.2]
    )
    np.testing.assert_array_equal(v, before)


def test_counterexample(demo):
    data = read("results/gain-review.csv")
    assert len(data) == 600 and set(Counter(r["case"] for r in data).values()) == {100}
    assert all(
        float(r["original"]) == float(r["alternate"])
        for r in data
        if r["adjusted"] == "0"
    )
    for key, prefix in [("sample", "sample_"), ("tip", "")]:
        a, b = [
            np.array([float(r[prefix + c]) for r in data if r["case"] == "step30"])
            for c in ("original", "alternate")
        ]
        w = demo["worlds"][key]
        assert sum(b > a) == w["worse"] and sum(b < a) == w["better"]
        np.testing.assert_allclose(w["errors"], [a.mean(), b.mean()])
    assert (
        demo["worlds"]["sample"]["worse"] == 98
        and demo["worlds"]["tip"]["better"] == 52
    )


def test_agents_and_replay(demo):
    rows = read("experiments/matched_agent.csv")
    assert len(rows) == 240
    for group, n, ai, fixed in [
        ("original", 12, 12, 11),
        ("other", 7, 7, 5),
        ("unmodified", 221, 0, 0),
    ]:
        rr = [r for r in rows if r["group"] == group]
        assert len(rr) == n
        assert sum(int(r["agent_excluded"]) for r in rr) == ai
        assert sum(int(r["rules_excluded"]) for r in rr) == fixed
    assert set(map(int, demo["agents"])) == set(range(13, 37))
    for k, a in demo["agents"].items():
        log = json.loads((ROOT / f"results/agent/scan_{int(k):03d}.json").read_text())
        assert a["steps"] == log["calls"] and a["sites"] == log["sites"]
        assert a["labels"] == [
            log["labels"].get(str(i + 1), "normal") for i in range(len(a["sites"]))
        ]
        calls = sum(
            len(re.findall(r"\d+\s*,\s*\d+", arg))
            for cmd, arg in a["steps"]
            if cmd == "measure"
        )
        assert calls + 10 == len(a["curves"]) == len(a["sites"]) <= 50
    assert demo["agents"]["29"]["onset"] == 18


def test_no_unresolved_demo_template(demo):
    template = (ROOT / "scripts/demo.html").read_text()
    assets = ROOT / "scripts/assets"
    template = template.replace(
        "__INTER_WOFF2__",
        base64.b64encode((assets / "Inter.woff2").read_bytes()).decode("ascii"),
    ).replace("__INTER_OFL__", (assets / "Inter-OFL.txt").read_text())
    raw = (ROOT / "demo/index.html").read_text()
    assert (
        template.replace(
            "__DEMO_DATA__",
            json.dumps(demo, separators=(",", ":"), allow_nan=False).replace(
                "<", r"\u003c"
            ),
        )
        == raw
    )


def test_flat_truth_has_no_relative_error():
    from types import SimpleNamespace
    from novelty import _score

    run = SimpleNamespace(measured=[], artifacts=[], rmse=[0.2], truth=np.ones(10))
    with np.errstate(divide="raise", invalid="raise"):
        assert np.isnan(_score([run], [], False)["map_error_relative"])


def test_replay_frames_and_manual_sites(demo):
    from PIL import Image

    with Image.open(ROOT / "results" / "three-causes.gif") as movie:
        assert movie.n_frames == 5 and movie.size == (1200, 570)
    for triplet in demo["runs"].values():
        for example in triplet.values():
            assert len(set(map(tuple, example["sites"][11:]))) == 5


def test_voltage_offset_preserves_scoring_target_and_call_order():
    from voltage_shift import VoltageShift, shift

    v = np.linspace(0, 1, 5)
    y = v**2
    with pytest.raises(ValueError):
        shift(v[::-1], y, 0.5)
    np.testing.assert_allclose(shift(v, y, 0.25), [0, 0, 1 / 16, 0.25, 9 / 16])
    twins = [
        VoltageShift(np.zeros((1, 1)), y.reshape(1, 1, -1), v, mv, 2, 7)
        for mv in (0, 250)
    ]
    a, b = twins
    np.testing.assert_array_equal(a.measure(0, 0), b.measure(0, 0))
    assert a.measure(0, 0)[-1] > b.measure(0, 0)[-1]
    np.testing.assert_array_equal(b.full_spectra_for_scoring()[0, 0], y)


def test_voltage_panel_matches_all_runs(demo):
    rows = read("results/voltage-shift.csv")
    assert len(rows) == 500
    for mv, counts in [
        (0, (0, 0)),
        (50, (45, 0)),
        (100, (100, 0)),
        (200, (100, 91)),
        (300, (100, 100)),
    ]:
        rr = [r for r in rows if int(r["offset_mv"]) == mv]
        assert {int(r["seed"]) for r in rr} == set(range(44000, 44100))
        d = demo["shifts"][str(mv)]
        assert len(d["trace"]) == 128
        assert all(not r["warning"] or int(r["warning"]) >= int(r["onset"]) for r in rr)
        assert (
            (d["warnings"], d["stops"])
            == counts
            == tuple(sum(bool(r[k]) for r in rr) for k in ("warning", "stop"))
        )
        assert d["retained"] == pytest.approx(np.mean([int(r["retained"]) for r in rr]))
