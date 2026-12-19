import numpy as np
from src.config import load_config
from src.uncertainty import disagreement_map, uncertainty_regions, deviation_map
from src.anomaly_detection import anomaly_scores, compute_anomaly


def test_disagreement_extremes():
    a = np.zeros((8, 8), bool); b = a.copy(); a[:4] = True
    d = disagreement_map({"a": a, "b": b})
    assert d.max() == 1.0 and disagreement_map({"a": a, "b": a.copy()}).max() == 0.0


def test_regions_and_deviation():
    u = np.zeros((30, 30), np.float32); u[5:15, 5:15] = 0.9
    r = uncertainty_regions(u, 0.3, 10)
    assert len(r) == 1 and r.loc[0, "size"] == 100
    m = np.zeros((6, 6), bool); o = np.ones((6, 6), bool)
    assert deviation_map(m, [o, o]).all()


def test_all_detectors_find_planted_outliers():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)); X[:5] += 8
    for m in ("isolation_forest", "lof", "robust", "ensemble"):
        s = anomaly_scores(X, m)
        assert set(np.argsort(s)[-5:]) == set(range(5)), m


def test_compute_anomaly_flags_corrupted_variant():
    cfg = load_config()
    rng = np.random.default_rng(1)
    img = rng.random((128, 128)).astype(np.float32)
    good = np.zeros((128, 128), bool); good[20:60, 20:60] = True; good[80:110, 70:120] = True
    bad = rng.random((128, 128)) < 0.4
    masks = {"g1": good, "g2": good.copy(), "g3": good.copy(), "bad": bad}
    s, maps, _ = compute_anomaly(img, img, masks, None, cfg)
    assert s["bad"] > max(s["g1"], s["g2"], s["g3"])
