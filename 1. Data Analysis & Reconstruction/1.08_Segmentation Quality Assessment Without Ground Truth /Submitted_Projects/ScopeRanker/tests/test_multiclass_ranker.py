"""Tests for the multiclass feature extractor and learned ranker. All data here is SYNTHETIC."""
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from src.quality_metrics.multiclass import candidate_features, boundary_map, mode_filter
from src.ranking.learned import within_image_features, fit_ranker, score_ranker, FEATURE_SETS


def _scene(seed):
    """SYNTHETIC image with three bright/dark regions and a clean reference label map."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((96, 128), np.uint8)
    lab[20:80, 30:60] = 2; lab[20:80, 60:100] = 4; lab[45:50, 30:100] = 1
    img = np.choose(lab, [0.5, 0.9, 0.7, 0.5, 0.1]) + rng.normal(0, 0.05, lab.shape)
    return (img * 255).clip(0, 255).astype(np.uint8), lab


def _degrade(lab, rng, shift):
    out = np.roll(lab, shift, axis=1).copy()
    for _ in range(6):
        y, x = rng.integers(5, 90), rng.integers(5, 120)
        out[y:y + 3, x:x + 3] = rng.integers(0, 5)
    return out


def test_boundary_and_mode_filter():
    lab = np.zeros((10, 10), np.uint8); lab[3:7, 3:7] = 2; lab[0, 0] = 1
    assert boundary_map(lab)[3, 3] and not boundary_map(lab)[5, 5]
    assert mode_filter(lab, 3, 4)[0, 0] == 0 and mode_filter(lab, 3, 4)[5, 5] == 2


def test_features_prefer_clean_label():
    img, lab = _scene(0)
    rng = np.random.default_rng(1)
    rows = {r["variant"]: r for r in candidate_features(img, {"A": lab, "B": _degrade(lab, rng, 4), "C": _degrade(lab, rng, -5)})}
    assert rows["A"]["band_r2"] > max(rows["B"]["band_r2"], rows["C"]["band_r2"])
    assert rows["A"]["n_small_components"] < rows["B"]["n_small_components"]
    assert all(np.isfinite(rows["A"][k]) for k in ("edge_contrast", "mean_disagree", "dissent_support"))


def test_within_image_features_are_centred():
    df = pd.DataFrame({"image_id": ["a"] * 3 + ["b"] * 3, "f": [1.0, 2, 3, 10, 10, 10]})
    z = within_image_features(df, ["f"])
    assert abs(z.f_z[:3].sum()) < 1e-9 and (z.f_z[3:] == 0).all() and z.f_r.tolist()[:3] == [-1, 0, 1]


def test_ranker_learns_and_generalises():
    rng = np.random.default_rng(2)
    rows = []
    for i in range(24):
        img, lab = _scene(i)
        labs = {"A": _degrade(lab, rng, 3), "B": lab, "C": _degrade(lab, rng, -4)}
        for r in candidate_features(img, labs):
            rows.append({"image_id": f"im{i:02d}", "y": int(r["variant"] == "B"), **r})
    df = pd.DataFrame(rows)
    cols = [c for c in FEATURE_SETS["all"] if c in df]
    tr, te = df[df.image_id < "im16"], df[df.image_id >= "im16"]
    for kind in ("logistic", "boosting"):
        s = score_ranker(fit_ranker(tr, tr.y, cols, kind), te)
        top = te.assign(s=s).sort_values("s").groupby("image_id").tail(1)
        assert top.y.mean() > 0.8
