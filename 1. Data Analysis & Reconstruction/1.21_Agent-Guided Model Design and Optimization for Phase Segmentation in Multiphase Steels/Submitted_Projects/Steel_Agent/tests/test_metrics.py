"""Hand-checked tests for the FROZEN scoring code (src/steelseg/metrics.py).
They prove the numbers in every log and report are computed the way we say they are.

Run:  uv run python tests/test_metrics.py      (or, with pytest installed:  uv run pytest tests/)
Needs only numpy (no torch, no data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from steelseg.metrics import IGNORE, confusion, martensite_fraction, score  # noqa: E402

TOL = 1e-9


def close(a, b):
    return abs(a - b) < TOL


def test_perfect_prediction():
    t = np.array([[0, 1], [1, IGNORE]], np.uint8)
    p = np.where(t == IGNORE, 0, t)
    s = score([p], [t])
    for k in ["iou_ferrite", "iou_martensite", "miou", "pixel_acc",
              "precision_ferrite", "recall_ferrite", "precision_martensite", "recall_martensite"]:
        assert close(s[k], 1.0), k
    assert close(s["frac_err_pp_mae"], 0.0)


def test_hand_computed_case():
    # labelled pixels (truth -> pred): 0->0, 1->1, 1->0 ; the 255 pixel is ignored
    t = np.array([[0, 1], [1, IGNORE]], np.uint8)
    p = np.array([[0, 1], [0, 1]], np.uint8)
    s = score([p], [t])
    # ferrite: TP=1 FP=1 FN=0  -> IoU 1/2, precision 1/2, recall 1
    assert close(s["iou_ferrite"], 0.5) and close(s["precision_ferrite"], 0.5) and close(s["recall_ferrite"], 1.0)
    # martensite: TP=1 FP=0 FN=1 -> IoU 1/2, precision 1, recall 1/2
    assert close(s["iou_martensite"], 0.5) and close(s["precision_martensite"], 1.0) and close(s["recall_martensite"], 0.5)
    assert close(s["miou"], 0.5) and close(s["pixel_acc"], 2 / 3)
    # martensite share: pred 1/3, truth 2/3 -> signed error -33.33 pp
    assert close(s["frac_err_pp_mean_signed"], -100 / 3) and close(s["frac_err_pp_mae"], 100 / 3)


def test_ignore_pixels_never_count():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, (64, 64)).astype(np.uint8)
    t[rng.random((64, 64)) < 0.2] = IGNORE
    p = rng.integers(0, 2, (64, 64)).astype(np.uint8)
    p2 = p.copy()
    p2[t == IGNORE] = 1 - p2[t == IGNORE]  # change the prediction ONLY on ignored pixels
    a, b = score([p], [t]), score([p2], [t])
    for k, v in a.items():
        assert v == b[k], k


def test_scores_are_pooled_over_pixels_not_averaged_over_images():
    # image 1: 4 martensite pixels all right; image 2: 1 martensite pixel missed
    t1, p1 = np.ones((2, 2), np.uint8), np.ones((2, 2), np.uint8)
    t2, p2 = np.array([[1, 0]], np.uint8), np.array([[0, 0]], np.uint8)
    s = score([p1, p2], [t1, t2])
    # pooled martensite: TP=4 FN=1 FP=0 -> IoU 4/5 (a per-image mean would give 0.5)
    assert close(s["iou_martensite"], 0.8)
    # fraction error is per image, then averaged: errors 0 and -50 pp
    assert s["per_image_frac_err_pp"] == [0.0, -50.0]
    assert close(s["frac_err_pp_mean_signed"], -25.0) and close(s["frac_err_pp_mae"], 25.0)


def test_martensite_fraction_only_counts_labelled_pixels():
    m = np.array([1, 0, IGNORE, IGNORE], np.uint8)
    assert close(martensite_fraction(m), 0.5)
    assert np.isnan(martensite_fraction(np.full(3, IGNORE, np.uint8)))


def test_dice_formula_used_in_report():
    # report/make_report.py derives Dice from the pooled IoU: Dice = 2 IoU / (1 + IoU).
    # Check it equals the direct definition 2TP / (2TP + FP + FN) on random data.
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, (50, 50)).astype(np.uint8)
    t[rng.random((50, 50)) < 0.1] = IGNORE
    p = rng.integers(0, 2, (50, 50)).astype(np.uint8)
    cm, s = confusion(p, t), score([p], [t])
    for c, name in [(0, "ferrite"), (1, "martensite")]:
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        iou = s[f"iou_{name}"]
        assert close(2 * iou / (1 + iou), 2 * tp / (2 * tp + fp + fn)), name


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
