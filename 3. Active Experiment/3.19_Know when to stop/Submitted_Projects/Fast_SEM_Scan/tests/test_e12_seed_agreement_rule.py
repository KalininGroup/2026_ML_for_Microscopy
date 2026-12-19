"""CPU checks of scripts/e12_seed_agreement_rule.py (E12, post hoc; logs/e12_choices_before_run.md) and of its
independent check scripts/e12_verify.py, on fabricated numbers only (no data, labels or maps): the range and the
inclusive threshold, the two-step decision, beam (an upgraded field pays fast + slow), the metrics with the
starter's weighting and with plain image means, near misses, the fusion call, and that the verifier recomputes the
E12 script's numbers from its saved rows."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")  # ours.fuse needs OpenCV

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e12 = load("e12_seed_agreement_rule")
ver = load("e12_verify")

# fractions exact in binary, so ranges are exact: 0.25 .. 0.28125 is 3.125 pp
A, B = 0.25, 0.28125


def test_range_and_mean():
    assert e12.range_pp([A, B, A]) == 3.125
    assert e12.range_pp([0.4, 0.4, 0.4]) == 0.0
    assert e12.mean3([0.25, 0.5, 0.75]) == 0.5


def test_step1_accept_is_inclusive():
    d = e12.decide([A, B, A], [0.0, 0.5, 1.0], tau=3.125)
    assert (d["decision"], d["stage"], d["accepted"], d["slow_scan"]) == ("accept_fast", 1, True, False)
    assert d["final_estimate"] == e12.mean3([A, B, A])
    assert d["fused_estimate"] is None


def test_step2_accept_and_abstain():
    fused_tight = [0.30, 0.30, 0.30]
    d = e12.decide([A, B, A], fused_tight, tau=3.0)
    assert (d["decision"], d["stage"], d["accepted"], d["slow_scan"]) == ("accept_slow", 2, True, True)
    assert d["final_estimate"] == pytest.approx(0.30)
    d = e12.decide([A, B, A], [A, B, B], tau=3.0)  # fused range 3.125 > 3.0
    assert (d["decision"], d["stage"], d["accepted"], d["slow_scan"]) == ("abstain", 2, False, True)
    assert d["final_estimate"] == e12.mean3([A, B, B])  # forced answer uses the fused estimate
    d = e12.decide([A, B, A], [A, B, B], tau=3.125)  # same tau at both steps, inclusive
    assert d["decision"] == "accept_fast"


def test_no_slow_image_abstains_at_step1():
    d = e12.decide([A, B, A], None, tau=1.0)
    assert (d["decision"], d["accepted"], d["slow_scan"]) == ("abstain_no_slow_image", False, False)


def test_charged():
    assert e12.charged(3.0, 100.0, False) == 3.0
    assert e12.charged(3.0, 100.0, True) == 103.0


def items():
    """Two specimens of different size so that the starter's weighting differs from a plain mean."""
    mk = lambda spec, roi, fast, fused, ref, cf: {"specimen": spec, "fold": f"outer_{spec}", "roi": roi,
                                                  "fast": fast, "fused": fused, "fused_modes": ["pixel"] * 3,
                                                  "reference": ref, "cost_fast": cf, "cost_slow": 100.0}
    return [
        mk("S1", "a", [0.50, 0.50, 0.50], [0.5, 0.5, 0.5], 0.44, 1.0),      # accept fast, 6 pp off: wrong accept
        mk("S1", "b", [0.40, 0.45, 0.50], [0.41, 0.41, 0.41], 0.37, 1.0),   # slow, accept, 4 pp off: near miss
        mk("S1", "c", [0.40, 0.45, 0.50], [0.30, 0.35, 0.40], 0.35, 1.0),   # slow, abstain, 0 pp at fused mean
        mk("S2", "d", [0.20, 0.20, 0.20], [0.2, 0.2, 0.2], 0.21, 2.0),      # accept fast, 1 pp off
    ]


def test_apply_rule_and_metrics():
    rows = e12.apply_rule(items(), 2.5, "t")
    by = {r["roi"]: r for r in rows}
    assert [by[k]["decision"] for k in "abcd"] == ["accept_fast", "accept_slow", "abstain", "accept_fast"]
    assert by["c"]["error_pp"] == pytest.approx(0.0, abs=1e-12)
    assert [by[k]["cost_charged"] for k in "abcd"] == [1.0, 101.0, 101.0, 2.0]
    m = e12.metrics(rows, "specimen")
    assert (m["wrong_accepts"], m["n_accepted"], m["slow_scans"], m["near_misses"]) == (1, 3, 2, 1)
    assert (m["accepted_step1"], m["accepted_step2"], m["abstained"]) == (2, 1, 1)
    errs = {k: by[k]["error_pp"] for k in "abcd"}
    assert m["coverage"] == pytest.approx((2 / 3 + 1) / 2)
    assert m["mae_all_pp"] == pytest.approx(((errs["a"] + errs["b"] + errs["c"]) / 3 + errs["d"]) / 2)
    assert m["mae_accepted_pp"] == pytest.approx(((errs["a"] + errs["b"]) / 2 + errs["d"]) / 2)
    assert m["raw_beam"] == pytest.approx(205.0 / 5.0)
    mi = e12.metrics(rows, "image")
    assert mi["coverage"] == 0.75
    assert mi["mae_all_pp"] == pytest.approx(sum(errs.values()) / 4)


def test_fused_fraction_is_the_control_fusion():
    rng = np.random.default_rng(0)
    p = rng.random((128, 128)).astype(np.float16)
    fr, mode = e12.fused_fraction(p, p)
    assert mode == "pixel"
    assert fr == float(np.mean(p.astype(np.float32) > 0.5))
    const = np.zeros((128, 128), np.float16)  # alignment fails: mean of the two per-view fractions
    fr, mode = e12.fused_fraction(p, const)
    assert mode == "fraction_mean"
    assert fr == pytest.approx(float(np.mean(p.astype(np.float32) > 0.5)) / 2)


def test_verifier_recomputes_saved_rows(tmp_path):
    its = items()
    rows = [r for tau in e12.TAUS for r in e12.apply_rule(its, tau, "main")]
    e12.write_csv(tmp_path / "main_fields_rows.csv", rows, e12.ROW_FIELDS)
    sweep = [{"set": "main", "group": "all", "tau_pp": t,
              **e12.metrics([r for r in rows if r["tau_pp"] == t], "specimen")} for t in e12.TAUS]
    e12.write_csv(tmp_path / "sweep.csv", sweep)
    d = ver.recompute_fields(pd.read_csv(tmp_path / "main_fields_rows.csv"))
    ours = ver.recompute_sweep(d)
    theirs = pd.read_csv(tmp_path / "sweep.csv")[["tau_pp", *ver.INTS, *ver.FLOATS]]
    problems, fproblems, worst = ver.compare(d, ours, theirs)
    assert problems == [] and fproblems == []
    assert worst <= 1e-12
    # a changed decision is caught
    bad = theirs.copy()
    bad.loc[0, "wrong_accepts"] += 1
    problems, _, _ = ver.compare(d, ours, bad)
    assert problems
