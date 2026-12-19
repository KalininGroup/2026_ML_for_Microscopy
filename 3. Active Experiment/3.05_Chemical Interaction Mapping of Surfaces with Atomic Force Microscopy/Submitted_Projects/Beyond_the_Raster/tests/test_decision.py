"""Regional design, budget, leakage, and paired-statistics checks; no HDF5 required."""
from contextlib import nullcontext
from dataclasses import asdict
import json
import runpy
import sys

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from afm import decision, measure, reference, setup
from afm.balance_report import aggregate
from afm.decision_report import gap_stats, regional, summarize, validate_log
from afm.experiment import protocol
from afm.measure import Reading
from afm.policy import COUNTS, Policy
from afm.reconstruct import LEVELS, SIGMA, kernel
from afm.setup import Instrument, ROOT


PROBE = Instrument(2080, 28520, 0.4)


class FixtureMeter:
    """Deterministic test input, not used to generate any experimental results."""

    def __init__(self, offset=0.0):
        self.history = []
        self.offset = offset

    def measure(self, x, y, z, dwell):
        last = self.history[-1].seconds if self.history else 0.0
        drive = -3*np.exp(-z/4) + np.cos(x + self.offset)*np.exp(-z)
        self.history.append(Reading(x, y, z, dwell, last+dwell, len(self.history)+1,
                                    0., drive, 0.))


def commands(meter):
    return np.array([(r.x, r.y, r.z, r.dwell) for r in meter.history])


def test_region_contrasts_are_arithmetic_means_in_mev_with_no_offset():
    xy = reference.grid(protocol())
    w = decision.region_weights(xy)
    assert (w > 0).sum(axis=1).tolist() == [32]*4
    assert (w < 0).sum(axis=1).tolist() == [284, 196, 184, 400]
    np.testing.assert_allclose(w.sum(axis=1), 0., atol=1e-14)
    r = np.linalg.norm(xy - 9.95, axis=1)
    energy = np.where(r <= 1, 0.007, np.where(r <= 3, 0.003, 0.))
    for baseline in (0., -1.2):
        gaps = regional((energy + baseline)[None, :], w)
        assert gaps["ring"] == pytest.approx(4.)
        assert gaps["corners"] == pytest.approx(7.)


def test_greedy_choice_matches_direct_ordinary_kriging_variance(monkeypatch):
    # Independently condition the whole augmented system for each candidate,
    # rather than using the rank-one variance drop in the acquisition routine.
    spec = tuple(protocol()["xy_A"])
    xy, w = decision.design_grid(spec)
    power, coeff, gap = 0.1, 0.03, np.array([0.003, -0.08])
    observed = np.array([[1., 1.], [5., 6.], [8., 11.], [15., 14.]])
    choices = decision.candidates(0)[[0, 4, 8, 19, 21, 42, 54]]
    monkeypatch.setattr(decision, "candidates", lambda j: choices)
    prior = np.diag(w @ kernel(cdist(xy, xy), 2.2) @ w.T)

    def variance(points):
        n = len(points)
        system = np.ones((n+1, n+1))
        system[:-1, :-1] = kernel(cdist(points, points), 2.2) + np.eye(n)*SIGMA**2/power
        system[-1, -1] = 0.
        rhs = np.vstack([kernel(cdist(points, xy), 2.2) @ w.T, np.zeros(2)])
        return prior - np.sum(rhs*np.linalg.solve(system, rhs), axis=0)

    var = variance(observed)
    scale = coeff**2*power
    gains = [np.sum(scale*(var-variance(np.vstack((observed, c)))) /
                    (gap**2 + scale*var + 1e-12)) for c in choices]
    selected = decision.select_local(spec, 0, observed, power, gap, coeff, slots=1)
    np.testing.assert_allclose(selected[0], choices[np.argmax(gains)])


def test_frozen_policies_match_budget_and_feedback_starts_after_packet_one(monkeypatch):
    p = protocol()
    for name in ("dense", "truth"):
        monkeypatch.setattr(reference, name, lambda *a: pytest.fail("evaluation data accessed"))
    scans = {}
    for method in ("fixed", "sobol", "targeted", "active"):
        meter = FixtureMeter()
        changes = decision.acquire(meter, method, PROBE, p)
        expected = [100, 200] if method == "active" else []
        assert [r["after"] for r in changes] == expected
        records = [asdict(r) for r in meter.history]
        assert validate_log(records, dict(reads=300, seconds=15)) == meter.history
        scans[method] = commands(meter)
    np.testing.assert_array_equal(scans["active"][:100], scans["targeted"][:100])
    assert not np.array_equal(scans["active"][100:], scans["targeted"][100:])
    different_signal = FixtureMeter(offset=1.6)
    decision.acquire(different_signal, "active", PROBE, p)
    np.testing.assert_array_equal(commands(different_signal)[:100], scans["active"][:100])
    assert not np.array_equal(commands(different_signal)[100:], scans["active"][100:])
    fixed = FixtureMeter()
    policy = Policy("fixed", PROBE, p)
    for i in range(3):
        policy.packet(fixed, i)
    np.testing.assert_array_equal(commands(fixed), scans["fixed"])
    # Repeated points and an altered intermediate timestamp both invalidate a log.
    for change in (dict(seconds=1.), dict(x=records[0]["x"], y=records[0]["y"])):
        with pytest.raises(ValueError, match="Unmatched"):
            validate_log([records[0], records[1] | change, *records[2:]],
                         dict(reads=300, seconds=15))


@pytest.mark.parametrize("slots", [0, 1, 2, 3, 4])
def test_first_packet_dose_keeps_fixed_prefix_per_plane(slots):
    p = protocol()
    meter = FixtureMeter()
    assert not decision.acquire(meter, "active", PROBE, p, slots=slots, packets=1)
    assert len(meter.history) == 100 and meter.history[-1].seconds == pytest.approx(5.)
    schedule = commands(meter)
    baseline = Policy("fixed", PROBE, p)
    for j, (z, count) in enumerate(zip(LEVELS, COUNTS)):
        n = slots if j < 6 else 0
        points = schedule[schedule[:, 2] == z, :2]
        assert len(points) == count
        np.testing.assert_array_equal(points[:count-n], [baseline.choose(j) for _ in range(count-n)])
        if n:
            np.testing.assert_array_equal(points[-n:], decision.stencil(j)[0, :n])


@pytest.mark.parametrize("method,seconds", [("targeted", 10), ("active", 15)])
def test_standalone_scan_exports_regional_prefix_without_scores(monkeypatch, tmp_path,
                                                               method, seconds):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setattr(setup, "verify", lambda: None)
    monkeypatch.setattr(setup, "RUNS", tmp_path)
    monkeypatch.setattr(setup, "instrument", lambda path: PROBE)
    monkeypatch.setattr(measure, "session", lambda *args: nullcontext(FixtureMeter()))
    monkeypatch.setattr(reference, "dense", lambda *a: pytest.fail("evaluation data accessed"))
    argv = ["scan.py", "--method", method, "--heights", "0", "1", "--seconds"]
    monkeypatch.setattr(sys, "argv", [*argv, "20"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(ROOT / "scan.py"), run_name="__main__")
    assert stop.value.code == 2 and not list(tmp_path.iterdir())
    monkeypatch.setattr(sys, "argv", [*argv, str(seconds)])
    runpy.run_path(str(ROOT / "scan.py"), run_name="__main__")
    name = f"scan-{method}-noisy-101-{seconds}s"
    log = json.loads((tmp_path / (name+".json")).read_text())
    assert len(log["readings"]) == seconds*20
    assert log["readings"][-1]["seconds"] == pytest.approx(seconds)
    with np.load(tmp_path / (name+".npz")) as maps:
        assert maps["total_eV"].shape == (2, 64, 64)
        np.testing.assert_allclose(maps["total_eV"], maps["apex_eV"] + maps["bulk_eV"])


def test_joint_outcome_requires_same_seed_and_strict_sign():
    def row(slots, seed, gap, passed):
        return dict(slots=slots, seed=seed, hit=passed, total=1., near_contrast=2.,
                    gaps={"ring": gap})

    trials = [row(0, 10, 1., True), row(0, 11, -1., False),
              row(1, 11, 1., False), row(1, 10, 0., True)]
    spec = dict(slots=[0, 1], seeds=[10, 11])
    summary, paired = aggregate(trials, {"ring": 1.}, spec)
    assert summary["1"]["passed"] == summary["1"]["ring"]["sign_correct"] == 1
    assert summary["1"]["joint"] == 0 and summary["0"]["joint"] == 1
    assert paired["1"]["joint_losses"] == 1
    assert paired["1"]["absolute_ring_error"]["sd"] == pytest.approx(3/np.sqrt(2))
    for unmatched in (trials[:-1], trials + [trials[0]]):
        with pytest.raises(ValueError, match="exactly one"):
            aggregate(unmatched, {"ring": 1.}, spec)
    assert gap_stats([-1.]*12, 1.)["exact_95"] == pytest.approx([0., 1.-0.025**(1/12)])


def test_published_summaries_recompute_from_disjoint_paired_trials():
    def load(name):
        return json.loads((ROOT / name).read_text(encoding="utf-8"))

    def compare(actual, saved):
        # Allow last-bit differences in t quantiles and reductions across platforms.
        assert actual.keys() == saved.keys()
        for key, value in actual.items():
            if isinstance(value, dict):
                compare(value, saved[key])
            else:
                assert value == pytest.approx(saved[key], rel=1e-10, abs=1e-12)

    primary = load("results/decision.json")
    sweep = load("results/balance.json")
    assert primary["protocol"] == load("decision_protocol.json")
    assert sweep["protocol"] == load("balance_protocol.json")
    assert not set(primary["protocol"]["seeds"]).intersection(sweep["protocol"]["seeds"])
    compare(primary["reference_meV"], sweep["reference_meV"])
    for method in primary["protocol"]["methods"]:
        group = [r for r in primary["trials"] if r["method"] == method]
        assert [r["seed"] for r in group] == primary["protocol"]["seeds"]
        compare(summarize([r["curve"][-1] for r in group], primary["reference_meV"]),
                primary["summary"][method])
    assert all(t["n"] == 300 and t["seconds"] == 15. for t in sweep["trials"])
    summary, paired = aggregate(sweep["trials"], sweep["reference_meV"], sweep["protocol"])
    compare(summary, sweep["summary"])
    compare(paired, sweep["paired"])


def test_paired_repeat_scans_use_unselected_archived_schedules():
    def read(path):
        return json.loads((ROOT/path).read_text(encoding="utf-8"))

    study, source = read("results/reuse.json"), read("results/decision.json")
    spec = study["protocol"]
    assert spec == read("reuse_protocol.json")
    assert spec["donors"] == source["protocol"]["seeds"]
    assert not set(spec["seeds"]) & set(spec["donors"])
    assert study["reference_meV"] == pytest.approx(source["reference_meV"]["ring"])
    donors = {r["seed"]: r["xyz_sha256"] for r in source["trials"] if r["method"]=="active"}
    runs = {(r["seed"], r["method"]):r for r in study["trials"]}
    assert len(runs) == len(study["trials"]) == 36
    for seed, donor in zip(spec["seeds"], spec["donors"], strict=True):
        reused = runs[seed, "reused"]
        assert reused["donor_seed"] == donor and reused["xyz_sha256"] == donors[donor]
        assert all(r["different_commands"] == 0 for r in reused["curve"])
    for i, seconds in enumerate(("10", "15")):
        summary = study["summary"][seconds]
        outcomes = {}
        errors = {}
        for method, group in summary["groups"].items():
            rows = [runs[seed, method]["curve"][i] for seed in spec["seeds"]]
            assert all(r["n"] == int(seconds)*20 for r in rows)
            gaps = np.array([r["gap"] for r in rows])
            outcomes[method] = gaps*study["reference_meV"] > 0
            errors[method] = np.abs(gaps - study["reference_meV"])
            assert outcomes[method].sum() == group["sign"]
            assert errors[method].mean() == pytest.approx(group["abs_error"])
            assert sum(r["passed"] for r in rows) == group["passes"]
        assert summary["live_only"] == (outcomes["active"] & ~outcomes["reused"]).sum()
        assert summary["reused_only"] == (outcomes["reused"] & ~outcomes["active"]).sum()
        change = errors["active"]-errors["reused"]
        assert summary["paired_abs_error"]["mean"] == pytest.approx(change.mean())
