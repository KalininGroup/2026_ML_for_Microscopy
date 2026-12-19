"""METRIX-U1 unit + falsification tests.  Run: python -m pytest claude_u1/test_u1.py -q

Synthetic tests are labelled SYNTHETIC and never mixed with real SEM results.
The optional real-data access test needs data/processed (env METRIX_DATA).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from reliable_sem.v1 import BaseThresholdModel  # noqa: E402
from metrix_u1 import (AccessViolation, GuardedStore, SequentialStore, U1Model,  # noqa: E402
                       guarded_labels, infer_u1, stage_measure, _view_measure)

VIEWS = ("bse_low", "se_low", "bse_high", "se_high")


def _region(roi="R", specimen="S"):
    return {"roi": roi, "specimen": specimen, "crop_yxhw": [0, 0, 64, 64],
            "views": {v: {"dwell_s": 3e-7 if "low" in v else 1e-5} for v in VIEWS}}


def _images(frac=0.3, noise=0.05, seed=0):
    """SYNTHETIC two-phase image with true area fraction ~frac."""
    rng = np.random.default_rng(seed)
    truth = rng.random((64, 64)) < frac
    out = {}
    for i, v in enumerate(VIEWS):
        a = np.where(truth, 0.75, 0.25) + noise * rng.standard_normal((64, 64))
        out[v] = np.clip(a, 0, 1).astype(np.float32)
    return truth, out


def _model(B1=0.02, B2=0.02, med2=0.01, offset=0.0):
    base = BaseThresholdModel({v: (None, True) for v in VIEWS})
    v1 = type("V1", (), {"base": base, "se_offset": offset})()
    return U1Model(v1, offset, ("A", "B"), {"stage1": B1, "stage2": B2},
                   {"stage1": {}, "stage2": {}}, {"stage1": 0.01, "stage2": med2})


def _store(imgs, roi="R"):
    return lambda r, v: imgs[v]


# ---------------------------------------------------------------- access control
def test_unrequested_view_read_raises():
    _, imgs = _images()
    seq = SequentialStore("R", _store(imgs))
    with pytest.raises(AccessViolation):
        seq("R", "bse_high")
    seq.request("bse_low")
    seq("R", "bse_low")
    with pytest.raises(AccessViolation):
        seq("OTHER", "bse_low")


def test_stage1_reads_only_low_views_when_no_request():
    _, imgs = _images()
    seq = SequentialStore("R", _store(imgs))
    d = infer_u1(_region(), seq, _model(B1=0.30, B2=0.30), tau_pp=5)
    assert d["action"] == "ABSTAIN"
    assert {v for e, v in seq.log} == {"bse_low", "se_low"}
    assert d["n_acquisitions"] == 2


def test_bse_high_read_only_after_request():
    _, imgs = _images()
    seq = SequentialStore("R", _store(imgs))
    # stage-1 envelope too wide, predicted stage-2 within tolerance -> REQUEST
    d = infer_u1(_region(), seq, _model(B1=0.30, B2=0.0, med2=0.0), tau_pp=25)
    assert "bse_high" in d["requested"]
    assert seq.log.index(("request", "bse_high")) < seq.log.index(("read", "bse_high"))


def test_guarded_training_access():
    _, imgs = _images()
    g = GuardedStore(_store(imgs), ["HELD"])
    with pytest.raises(AccessViolation):
        g("HELD", "bse_low")
    lab = guarded_labels(lambda r: np.zeros((2, 2), bool), ["HELD"])
    with pytest.raises(AccessViolation):
        lab("HELD")
    assert lab("TRAIN").shape == (2, 2)


def test_inference_signature_has_no_label_argument():
    import inspect
    assert set(inspect.signature(infer_u1).parameters) == {"region", "seq", "model", "tau_pp"}


# ---------------------------------------------------------------- mathematics
def test_fused_error_equals_common_mode_exactly():
    """Two detectors: f - theta = common mode; disagreement = differential mode only."""
    rng = np.random.default_rng(1)
    for _ in range(100):
        theta, c, d = rng.random(), rng.normal(0, .1), rng.normal(0, .1)
        y1, y2 = theta + c + d, theta + c - d
        assert np.isclose(0.5 * (y1 + y2) - theta, c)
        assert np.isclose(abs(y1 - y2) / 2, abs(d))


def test_shared_bias_non_identifiable_SYNTHETIC():
    """Falsification of agreement-based certification: identical images, truths differing by 13 pp,
    give identical U1 outputs; any image-only rule must be wrong in at least one world."""
    _, imgs = _images(0.3, seed=3)
    outs = []
    for _ in ("world_theta", "world_theta_plus_13pp"):
        seq = SequentialStore("R", _store(imgs))
        outs.append(infer_u1(_region(), seq, _model(B1=0.0, B2=0.0), tau_pp=5))
    keys = ("action", "estimate", "half_width_pp", "interval_lo", "interval_hi")
    assert all(outs[0][k] == outs[1][k] for k in keys)
    est = outs[0]["estimate"]
    truths = (est, est + 0.13)
    assert sum(abs(est - t) <= 0.05 for t in truths) == 1


def test_bias_envelope_overrides_perfect_agreement():
    """Even with near-perfect detector agreement, B > tau forbids acceptance."""
    _, imgs = _images(noise=0.05)
    seq = SequentialStore("R", _store(imgs))
    d = infer_u1(_region(), seq, _model(B1=0.06, B2=0.06, med2=0.0), tau_pp=5)
    assert d["u_det_pp"] < 1.0 and d["u_meas_pp"] < 1.0 and d["action"] == "ABSTAIN"
    assert d["reason"] == "shared_bias_envelope_exceeds_tolerance"


def test_accept_when_certified():
    _, imgs = _images(noise=0.05)
    seq = SequentialStore("R", _store(imgs))
    d = infer_u1(_region(), seq, _model(B1=0.0), tau_pp=5)
    assert d["action"] == "ACCEPT" and d["half_width_pp"] <= 5


def test_sensitivity_grows_with_noise_SYNTHETIC():
    base = BaseThresholdModel({v: (None, True) for v in VIEWS})
    _, clean = _images(noise=0.05, seed=5)
    _, noisy = _images(noise=0.15, seed=5)
    assert _view_measure(noisy["bse_low"], "bse_low", base)["sens_half"] > \
        _view_measure(clean["bse_low"], "bse_low", base)["sens_half"]


def test_degenerate_histogram_flagged_as_fragile_SYNTHETIC():
    """Noise-free bimodal image: Otsu sits on a mode edge, so +/-delta flips a whole phase.
    U1 must report this as large sensitivity rather than as a precise measurement."""
    base = BaseThresholdModel({v: (None, True) for v in VIEWS})
    _, flat = _images(noise=0.0, seed=5)
    assert _view_measure(flat["bse_low"], "bse_low", base)["sens_half"] > 0.1


def test_interval_semantics_and_determinism():
    _, imgs = _images()
    a = infer_u1(_region(), SequentialStore("R", _store(imgs)), _model(), 5)
    b = infer_u1(_region(), SequentialStore("R", _store(imgs)), _model(), 5)
    assert a == b
    assert a["interval_lo"] <= a["meas_interval_lo"] <= a["estimate"] <= a["meas_interval_hi"] <= a["interval_hi"]
    assert "NON-IDENTIFIABLE" in a["shared_bias_status"]


# ---------------------------------------------------------------- real-data access audit (optional)
DATA = os.environ.get("METRIX_DATA", r"G:\michack3-work\data\processed")


@pytest.mark.skipif(not Path(DATA, "index.json").exists(), reason="real data not available")
def test_real_fold_access_and_reproduction():
    from reliable_sem.core import Dataset
    from reliable_sem.v1 import NormalizedStore
    from metrix_u1 import fit_u1
    ds = Dataset(DATA)
    store = NormalizedStore(ds)
    held, train, test = next(iter(ds.folds()))
    rois = [r["roi"] for r in test]
    model = fit_u1(train, GuardedStore(store, rois), guarded_labels(ds.label, rois))
    r = test[0]
    seq = SequentialStore(r["roi"], store)
    d = infer_u1(r, seq, model, 5)
    assert set(seq.requested) <= {"bse_low", "se_low", "bse_high"}
    assert "se_high" not in seq.requested
    assert d["bias_envelope_pp"] > 0
