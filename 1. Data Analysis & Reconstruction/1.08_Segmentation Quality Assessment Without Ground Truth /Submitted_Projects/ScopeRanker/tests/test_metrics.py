import numpy as np
from scipy import ndimage as ndi
from src.quality_metrics import (structural_metrics, boundary_metrics, spatial_metrics, dice, iou, agreement_metrics)
from src.preprocessing import normalise, gradient_magnitude


def test_dice_iou_known():
    a = np.zeros((10, 10), bool); a[:5] = True
    b = np.zeros((10, 10), bool); b[:5, :5] = True
    assert dice(a, a) == 1.0 and abs(dice(a, b) - 2 * 25 / 75) < 1e-9 and abs(iou(a, b) - 0.5) < 1e-9
    assert dice(~a & False, ~a & False) == 1.0


def test_structure_counts_fragments_and_holes():
    m = np.zeros((64, 64), bool); m[10:30, 10:30] = True; m[50, 50] = True; m[15:18, 15:18] = False
    r = structural_metrics(m, min_obj=8)
    assert r["n_objects"] == 2 and r["small_object_fraction"] == 0.5
    assert r["hole_fraction"] > 0
    assert structural_metrics(np.zeros((8, 8), bool))["n_objects"] == 0


def test_3d_structure_runs():
    m = np.zeros((20, 20, 20), bool); m[5:12, 5:12, 5:12] = True
    assert structural_metrics(m)["n_objects"] == 1


def test_edge_score_prefers_aligned_boundary():
    img = np.zeros((64, 64), np.float32); img[16:48, 16:48] = 1
    img = ndi.gaussian_filter(img, 1.0)
    n = normalise(img); g = gradient_magnitude(n); gs = np.sort(g.ravel())
    good = np.zeros((64, 64), bool); good[16:48, 16:48] = True
    bad = ndi.binary_dilation(good, iterations=4)
    assert boundary_metrics(good, g, gs)["edge_score"] > boundary_metrics(bad, g, gs)["edge_score"]


def test_speckle_detects_noise():
    clean = np.zeros((40, 40), bool); clean[10:30, 10:30] = True
    noisy = clean.copy(); noisy[2, 2] = noisy[35, 5] = noisy[5, 35] = True
    assert spatial_metrics(noisy, 16)["label_speckle"] > spatial_metrics(clean, 16)["label_speckle"]


def test_agreement_identical_and_single():
    m = np.zeros((20, 20), bool); m[5:15, 5:15] = True
    r = agreement_metrics({"a": m, "b": m.copy(), "c": m.copy()})
    assert r["a"]["consensus_dice"] == 1.0 and r["a"]["boundary_disagreement"] == 0.0
    s = agreement_metrics({"a": m})
    assert np.isnan(s["a"]["consensus_dice"])
