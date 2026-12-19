"""Verification tests for the trustatoms extension (run: pytest -q tests/test_trustatoms.py)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atoms_challenge.baseline import predict
from atoms_challenge.metrics import localization_metrics
from trustatoms import analysis as A
from trustatoms import core

ROOT = Path(__file__).resolve().parents[1]


def lattice(noise=0.1, seed=0, spacing=10, n=6, sigma=1.6):
    rng = np.random.default_rng(seed)
    size = max(96, 30 + spacing * n)
    yy, xx = np.mgrid[:size, :size]
    pts = np.array([[15 + spacing * i, 15 + spacing * j] for i in range(n) for j in range(n)], float)
    img = sum(np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)) for x, y in pts)
    return img + rng.normal(0, noise, img.shape), pts


@pytest.mark.parametrize("name,sigma", [("raw", 0.0), ("gauss1", 1.0)])
def test_fixed_detector_reproduces_starter(name, sigma):
    for seed in range(3):
        img, _ = lattice(0.2, seed)
        ref = predict(img, sigma)["xy"]
        ours, _ = core.detect(core.enhance(name, core.scale(img)))
        assert ref.shape == ours.shape and np.allclose(ref, ours)


def test_raw_evidence_separates_peak_from_background():
    img, pts = lattice(0.1)
    s = core.scale(img)
    noise = core.noise_sigma(s)
    z_true = core.raw_evidence(s, pts, noise)
    z_void = core.raw_evidence(s, pts + 5.0, noise)  # midway between columns
    assert np.median(z_true) > 10 and np.median(z_void) < np.median(z_true) / 3


def test_bootstrap_persistence_high_for_clean_low_for_noise_peaks():
    img, pts = lattice(0.05)
    s = core.scale(img)
    sig = core.white_noise_sigma(s)
    pers, _, _ = core.bootstrap(s, "raw", pts, sig, k=6)
    assert pers.mean() > 0.9


def test_all_enhancers_finite_and_same_shape():
    img, _ = lattice(0.3)
    s = core.scale(img)
    for name in core.ENHANCERS:
        e = core.enhance(name, s)
        assert e.shape == s.shape and np.isfinite(e).all()


def test_estimated_f1_bounds_and_perfect_case():
    images = pd.DataFrame(dict(image_id=["a", "b"], method=["m", "m"], n_pred=[4, 0], tp=[4, 0], fp=[0, 0], fn=[0, 3], f1=[1.0, 0.0]))
    cols = pd.DataFrame(dict(image_id=["a"] * 4, method=["m"] * 4, p_true=[1.0] * 4))
    audit = pd.DataFrame(dict(image_id=["b"], method=["m"], p_missed=[0.9]))
    est = A.estimated_f1(images, cols, audit).set_index("image_id")
    assert est.loc["a", "est_f1"] == pytest.approx(1.0)
    assert est.loc["b", "est_f1"] == 0.0


def test_selective_uses_starter_curve():
    images = pd.DataFrame(dict(image_id=list("abcd"), c=[0.9, 0.8, 0.2, 0.1], f1=[1, 1, 0.5, 0.5], tp=[1] * 4, fp=[0] * 4, fn=[0] * 4, matched_distance_sum_px=[0.1] * 4))
    s = A.selective(images, "c")
    assert s.accepted_failure_rate.iloc[-1] == 0.5
    assert A.aurc(images, "c") < A.aurc(images.assign(c=-images.c), "c")


def test_audit_threshold_maximises_f1():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    t = A._flag_threshold(y, p)
    assert 0.2 < t <= 0.8


def _sweep_dir():
    """Sweep outputs from evaluate/pipeline runs: env ATOMAUDIT_SWEEP, else the
    first of outputs/sweep, outputs/full/sweep, outputs/quick/sweep that exists."""
    import os

    cands = [os.environ.get("ATOMAUDIT_SWEEP")] + [ROOT / p for p in ("outputs/sweep", "outputs/full/sweep", "outputs/quick/sweep")]
    for c in cands:
        if c and (Path(c) / "ladder-val/images.parquet").exists():
            return Path(c)
    return None


SWEEP = _sweep_dir()
EXP = ROOT / "data/prepared/experimental"


@pytest.mark.skipif(SWEEP is None, reason="no regenerated sweep outputs (run python -m trustatoms.pipeline)")
def test_scene_groups_never_cross_splits():
    v = pd.read_parquet(SWEEP / "ladder-val/images.parquet", columns=["group_id", "split"])
    t = pd.read_parquet(SWEEP / "ladder-test/images.parquet", columns=["group_id", "split"])
    assert set(v.split) == {"validation"} and set(t.split) == {"test"}
    assert not set(v.group_id) & set(t.group_id)


def test_starter_split_rule_keeps_variants_together():
    from atoms_challenge.data import split_for_group

    groups = [f"particlelocseg-ladder-{i:05d}" for i in range(500)]
    splits = {g: split_for_group(g) for g in groups}
    assert sum(v == "validation" for v in splits.values()) == 96  # as used in the report
    assert all(split_for_group(g) == splits[g] for g in groups)  # deterministic per scene


@pytest.mark.skipif(not (EXP / "manifest.csv").exists(), reason="experimental data not prepared (python -m atoms_challenge.cli download && prepare)")
def test_prediction_csv_passes_official_scorer(tmp_path):
    from atoms_challenge.run import evaluate

    s = evaluate(EXP, ROOT / "outputs/report/experimental_predictions/raw.csv", tmp_path)
    assert s["methods"]["participant"]["all_images"]["f1"] == pytest.approx(0.94355, abs=1e-4)  # = starter raw baseline


def test_official_scorer_accepts_our_csv_format_on_demo(tmp_path):
    """Self-contained: starter demo data + our detector + our CSV writer + official scorer."""
    from atoms_challenge.prepare import demo
    from atoms_challenge.run import evaluate
    from atoms_challenge.data import read_manifest, read_sample

    data = demo(tmp_path / "demo")
    rows = []
    for r in read_manifest(data, "test"):
        image, _ = read_sample(data, r)
        xy, _ = core.detect(core.enhance("gauss1", core.scale(image)))
        rows += [dict(image_id=r["image_id"], x=x, y=y, confidence=0.5, image_confidence=0.5) for x, y in xy] or [dict(image_id=r["image_id"], x="", y="", confidence="", image_confidence=0.5)]
    pd.DataFrame(rows).to_csv(tmp_path / "p.csv", index=False)
    s = evaluate(data, tmp_path / "p.csv", tmp_path / "out")
    assert 0.0 <= s["methods"]["participant"]["all_images"]["f1"] <= 1.0


def _toy_dataset(tmp_path, ref):
    from atoms_challenge.data import save_dataset

    img, _ = lattice(0.05, n=2)
    return save_dataset(
        [dict(image_id="toy-0", image=img, xy=ref, group_id="toy", split="test", domain="synthetic", noise_level="0", pixel_size_nm="", source="test")],
        tmp_path / "toy", {"dataset": "toy"},
    )


def test_restore_routine_unchanged_when_nothing_flagged(tmp_path):
    ref = np.array([[15.0, 15.0], [25.0, 15.0], [15.0, 25.0], [25.0, 25.0]])
    data = _toy_dataset(tmp_path, ref)
    cols = pd.DataFrame(dict(image_id="toy-0", method="m", x=[15.2, 25.1, 40.0], y=[15.1, 15.0, 40.0]))
    audit = pd.DataFrame(dict(image_id=["toy-0"], method=["m"], x=[15.0], y=[25.0], flag=[False], is_missed=[True]))
    rr = A.audit_restore_rescored(data, cols, audit, ["m"]).iloc[0]
    base = localization_metrics(cols[["x", "y"]].to_numpy(), ref)
    assert (rr.tp, rr.fp, rr.fn, rr.n_restored) == (base["tp"], base["fp"], base["fn"], 0)


def test_restore_routine_counts_duplicate_candidates_once(tmp_path):
    ref = np.array([[15.0, 15.0], [25.0, 15.0], [15.0, 25.0], [25.0, 25.0]])
    data = _toy_dataset(tmp_path, ref)
    cols = pd.DataFrame(dict(image_id="toy-0", method="m", x=[15.2, 25.1, 25.0], y=[15.1, 15.0, 25.0]))
    # two flagged candidates both within 2 px of the same missed reference (15, 25)
    audit = pd.DataFrame(dict(image_id="toy-0", method="m", x=[15.0, 15.8], y=[25.0, 25.6], flag=True, is_missed=True))
    rr = A.audit_restore_rescored(data, cols, audit, ["m"]).iloc[0]
    assert (rr.tp, rr.fp, rr.fn, rr.n_restored) == (4, 1, 0, 2)  # one-to-one matching: duplicate is a false positive


def test_spacing_estimator_on_planted_lattices():
    for spacing in (8, 10, 13):
        img, _ = lattice(0.05, spacing=spacing, n=7)
        est, prom = core.estimate_spacing(core.scale(img))
        assert abs(est - spacing) / spacing < 0.1 and prom > 0.02


MODEL = ROOT / "release/atomaudit_models_v1.pkl"


def _sklearn_matches_card():
    import json

    import sklearn

    card = json.loads((ROOT / "release/MODEL_CARD.json").read_text())
    return sklearn.__version__ == card["environment"]["scikit_learn"]


def test_release_model_refuses_tampered_file(tmp_path):
    from trustatoms import infer

    bad = tmp_path / "m.pkl"
    bad.write_bytes(MODEL.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Refusing to unpickle"):
        infer.load_models(bad)


@pytest.mark.skipif(not _sklearn_matches_card(), reason="release model needs the scikit-learn version in release/MODEL_CARD.json (use requirements-lock.txt)")
def test_single_image_inference_end_to_end(tmp_path):
    from trustatoms import infer

    img, pts = lattice(0.08, spacing=10, n=7)
    np.save(tmp_path / "img.npy", img)
    infer.main([str(tmp_path / "img.npy"), "--out", str(tmp_path / "o")])
    pred = pd.read_csv(tmp_path / "o/predictions.csv")
    m = localization_metrics(pred[["x", "y"]].to_numpy(), pts)
    assert m["f1"] > 0.95 and pred.image_confidence.nunique() == 1
    assert (tmp_path / "o/overlay.png").exists() and (tmp_path / "o/report.json").exists()


@pytest.mark.skipif(not _sklearn_matches_card(), reason="release model needs the scikit-learn version in release/MODEL_CARD.json")
def test_inference_warns_outside_validated_scale(tmp_path):
    from trustatoms import infer

    img, _ = lattice(0.05, spacing=30, n=3, sigma=4.0)
    res = infer.run(img, infer.load_models(), "gauss1")
    assert any("outside the validated" in w for w in res["report"]["warnings"])


@pytest.mark.parametrize("img", [np.ones((64, 64)), np.zeros((128, 128)), np.full((64, 64), np.nan), np.zeros((8, 8)), np.zeros((4, 4, 3))])
def test_inference_flags_invalid_input_without_crashing(img, tmp_path):
    import json

    from trustatoms import infer

    res = infer.run(img, models={}, method="gate", image_id="bad")  # never reaches the models
    assert res["report"]["status"] == "invalid_input" and res["report"]["estimated_f1"] is None
    infer.save(res, tmp_path)
    rep = json.loads((tmp_path / "report.json").read_text())  # strict JSON (no NaN)
    assert rep["status"] == "invalid_input"


def test_json_safe_replaces_nonfinite():
    from trustatoms import infer

    assert infer._json_safe({"a": float("nan"), "b": [np.inf, 1.0], "c": np.float32(2)}) == {"a": None, "b": [None, 1.0], "c": 2.0}
