"""Fast CPU checks of the segmenter pipeline (ours.*): ignore band, augmentation
alignment, test-time-augmentation inverses, the fold guard, sampling, and that
prediction never reads a label file."""

import json
from pathlib import Path

import numpy as np
import pytest

# torch and OpenCV are not in the starter install that CI uses; skip there.
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
from scipy import ndimage, stats

from reliable_sem.core import Dataset
from reliable_sem.demo import make_demo
from ours.augment import PatchSource, crop_resize_orient
from ours.common import (
    IGNORE,
    SETTINGS,
    VIEWS,
    LeakageError,
    TrainingAccess,
    boundary_band,
    resolve_fold,
    training_target,
    warmup_steps,
    zscore_stats,
)
from ours.model import lr_factor
from ours.predict import TTA, forward_transform, inverse_transform, padded_logits, tta_member_probs

ORIENTS = [(lr, ud, k) for lr in (False, True) for ud in (False, True) for k in range(4)]


def blobs(shape, seed, q=0.6):
    field = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=shape), 4)
    return field > np.quantile(field, q)


def stripes(length, seed, other=64, vertical=True):
    """Label varying along one axis only; runs of 6-20 px."""
    rng = np.random.default_rng(seed)
    line, v = [], False
    while len(line) < length:
        line += [v] * int(rng.integers(6, 21))
        v = not v
    line = np.array(line[:length])
    return np.tile(line, (other, 1)) if vertical else np.tile(line[:, None], (1, other))


# ----------------------------------------------------------------- band


def test_band_is_within_2px_euclidean_of_other_class():
    for seed in range(3):
        lab = blobs((120, 90), seed)
        band = boundary_band(lab, 2)
        out_d = ndimage.distance_transform_edt(~lab)  # outside: distance to nearest carbide
        in_d = ndimage.distance_transform_edt(lab)  # inside: distance to nearest background
        expected = (~lab & (out_d <= 2)) | (lab & (in_d <= 2))
        assert np.array_equal(band, expected)


def test_band_on_square_and_image_edge():
    lab = np.zeros((20, 20), bool)
    lab[5:12, 0:9] = True  # touches the left image edge
    band = boundary_band(lab, 2)
    assert band[8, 8] and band[8, 9] and band[8, 10] and not band[8, 11]  # right edge, both sides
    assert band[8, 7] and not band[8, 6]  # 2 px inside, not 3
    assert not band[8, 0] and not band[8, 1]  # the image edge is not a phase boundary
    assert band[3, 2] and not band[2, 2]  # 2 px above the top edge, not 3
    y = training_target(lab)
    assert set(np.unique(y)) == {0, 1, IGNORE}
    assert np.array_equal(y == IGNORE, band) and np.array_equal(y == 1, lab & ~band)


@pytest.mark.parametrize("side", [410, 512, 640])
def test_band_moves_with_label_through_scale_flip_rot(side):
    lab = blobs((700, 700), 1)
    band = boundary_band(lab, 2)
    target = training_target(lab)
    for lr, ud, k in ORIENTS:
        args = (13, 31, side, 512, cv2.INTER_NEAREST_EXACT, lr, ud, k)
        t = crop_resize_orient(target, *args)
        lab_t = crop_resize_orient(lab.astype(np.uint8), *args).astype(bool)
        band_t = crop_resize_orient(band.astype(np.uint8), *args).astype(bool)
        assert np.array_equal(t, np.where(band_t, IGNORE, lab_t.astype(np.uint8)))
        # carbide and background never touch directly: the band always separates them
        for a, b in ((t[:, 1:], t[:, :-1]), (t[1:], t[:-1])):
            assert not np.any((a == 0) & (b == 1)) and not np.any((a == 1) & (b == 0))


# ------------------------------------------------------- augmentation alignment


def make_source(lab, settings=None, **kw):
    s = dict(SETTINGS, **(settings or {}))
    img = np.where(lab, 220, 30).astype(np.uint8)
    images = {("r", v): img for v in VIEWS}
    return PatchSource(images, {"r": kw.pop("target", training_target(lab))}, ["r"], s, 0, **kw)


@pytest.mark.parametrize("vertical", [True, False])
def test_image_and_label_stay_aligned_through_geometry(vertical):
    lab = stripes(900, 3, other=900, vertical=vertical)
    # 1. with the band: every non-band pixel has exactly its class's intensity
    src = make_source(lab, augment_intensity=False)
    for idx in range(40):
        x, y = src.sample(idx)
        keep = y != IGNORE
        assert np.allclose(x[keep], np.where(y[keep] == 1, 220 / 255, 30 / 255), atol=1e-5)
    # 2. without the band: bilinear image thresholded = nearest-exact label on every
    #    unambiguous pixel (catches sub-pixel offsets such as cv2.INTER_NEAREST's)
    src = make_source(lab, augment_intensity=False, target=lab.astype(np.uint8))
    scales = []
    for idx in range(40):
        x, y = src.sample(idx)
        sure = np.abs(x - 125 / 255) > 2 / 255
        assert np.array_equal((x > 125 / 255)[sure], (y == 1)[sure]), idx
        scales.append(src.params(idx)["side"])
    assert min(scales) < 450 and max(scales) > 600  # the scale range was exercised


def test_intensity_jitter_is_not_renormalised():
    lab = blobs((800, 800), 2)
    src = make_source(lab)
    geo = make_source(lab, augment_intensity=False)
    checked = 0
    for idx in range(200):
        p = src.params(idx)
        if p["blur_on"] or p["noise_on"]:
            continue
        x0, _ = geo.sample(idx)
        x, _ = src.sample(idx)
        img = src.images[(p["roi"], p["view"])]
        wt, wl, wh, ww = p["win"]
        assert wt <= p["top"] and p["top"] + p["side"] <= wt + wh  # window holds the crop
        assert wl <= p["left"] and p["left"] + p["side"] <= wl + ww
        mean, std = zscore_stats(img[wt:wt + wh, wl:wl + ww])
        g = np.clip(x0, 0, 1) ** p["gamma"] if p["gamma_on"] else x0
        expected = (g - mean) / std * p["contrast"] + p["brightness"]
        assert np.allclose(x, expected, atol=1e-5)
        checked += 1
    assert checked > 50


def test_samples_are_deterministic_per_index():
    src = make_source(blobs((700, 700), 4))
    a, b = src.batch(7, 3), src.batch(7, 3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(src.batch(8, 3)[0], a[0])


def test_region_and_view_sampling_is_uniform():
    s = dict(SETTINGS, patch=16, norm_window=64)
    rois = [f"r{i}" for i in range(8)]
    img = np.zeros((64, 64), np.uint8)
    src = PatchSource({(r, v): img for r in rois for v in VIEWS},
                      {r: np.zeros((64, 64), np.uint8) for r in rois}, rois, s, seed=0)
    draws = [src.params(i) for i in range(16000)]
    joint = np.zeros((8, 4))
    for p in draws:
        joint[rois.index(p["roi"]), VIEWS.index(p["view"])] += 1
    assert stats.chisquare(joint.sum(1)).pvalue > 1e-3
    assert stats.chisquare(joint.sum(0)).pvalue > 1e-3
    assert stats.chisquare(joint.ravel()).pvalue > 1e-3
    ks = np.bincount([p["k"] for p in draws], minlength=4)
    assert stats.chisquare(ks).pvalue > 1e-3


# ------------------------------------------------------------------- TTA


@pytest.mark.parametrize("shape", [(64, 64), (40, 56)])
def test_tta_inverse_is_exact(shape):
    x = torch.randn(1, 1, *shape)
    for k, f in TTA:
        assert torch.equal(inverse_transform(forward_transform(x, k, f), k, f), x)
    assert len({(k, f) for k, f in TTA}) == 8

    def pointwise(t):  # commutes with every rotation and flip
        return 3 * t - 0.5

    members = tta_member_probs(pointwise, x)
    assert members.shape == (8, 1, *shape)
    for m in members:  # geometry is exact (above); the vectorised sigmoid may differ by 1 ulp
        assert torch.allclose(m[None], torch.sigmoid(pointwise(x)), rtol=0, atol=1e-6)

    if shape[0] % 32 == 0 and shape[1] % 32 == 0:  # no padding, so a conv is equivariant
        box = torch.ones(1, 1, 3, 3) / 9  # symmetric kernel
        conv = lambda t: torch.nn.functional.conv2d(t, box, padding=1)  # noqa: E731
        members = tta_member_probs(conv, x)
        assert torch.allclose(members, members[:1].expand_as(members), atol=1e-6)

    ramp = lambda t: t + torch.linspace(-3, 3, t.shape[-1])  # noqa: E731  not equivariant
    members = tta_member_probs(ramp, x)
    assert not torch.allclose(members[0], members[2])  # the check above is not vacuous


def test_padding_for_sizes_not_multiple_of_32():
    x = torch.randn(1, 1, 40, 56)
    seen = []

    def fn(t):
        seen.append(tuple(t.shape[-2:]))
        return t * 2

    out = padded_logits(fn, x)
    assert seen == [(64, 64)] and torch.equal(out, x * 2)


# ----------------------------------------------------------------- folds


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo")
    make_demo(path, side=64)
    return Dataset(path)


def test_fold_guard_refuses_non_training_regions(demo):
    spec = resolve_fold(demo, "outer_synthetic_0")
    assert spec.train_specimens == {"synthetic_1", "synthetic_2"} and len(spec.train_rois) == 8
    assert spec.excluded_specimens == {"synthetic_0"} and len(spec.predict_rois) == 4
    access = TrainingAccess(demo, spec)
    access.image("synthetic_1_0", "bse_low")
    access.label("synthetic_2_3")
    with pytest.raises(LeakageError):
        access.image("synthetic_0_0", "bse_low")
    with pytest.raises(LeakageError):
        access.label("synthetic_0_3")
    with pytest.raises(LeakageError):
        access.label("not_a_region")

    inner = resolve_fold(demo, "inner_synthetic_1")
    assert inner.train_specimens == {"synthetic_1"} and len(inner.train_rois) == 4
    assert inner.excluded_specimens == {"synthetic_0", "synthetic_2"} and len(inner.predict_rois) == 8
    access = TrainingAccess(demo, inner)
    access.label("synthetic_1_2")
    for roi in ("synthetic_0_0", "synthetic_2_1"):
        with pytest.raises(LeakageError):
            access.image(roi, "se_low")
    for bad in ("outer_synthetic_9", "middle_synthetic_0", "outer"):
        with pytest.raises(ValueError):
            resolve_fold(demo, bad)


def test_folds_match_starter_folds(demo):
    for held_out, train, test in demo.folds():
        o = resolve_fold(demo, f"outer_{held_out}")
        i = resolve_fold(demo, f"inner_{held_out}")
        assert o.train_rois == [r["roi"] for r in train] == i.predict_rois
        assert o.predict_rois == [r["roi"] for r in test] == i.train_rois


def test_schedule_matches_nanowire_rule():
    assert warmup_steps(4000) == 400 and warmup_steps(20000) == 500 and warmup_steps(5) == 1
    assert lr_factor(0, 4000) == pytest.approx(1 / 400, rel=1e-3)
    assert lr_factor(399, 4000) == pytest.approx(0.5 * (1 + np.cos(np.pi * 399 / 4000)))
    assert lr_factor(3999, 4000) < 1e-6


# --------------------------------------------------- predict reads no labels


def test_predict_never_opens_labels(demo, tmp_path, monkeypatch):
    from ours import predict
    from ours.model import build_model

    fold, seed = "outer_synthetic_0", 0
    run = tmp_path / "runs" / fold / f"seed{seed}"
    run.mkdir(parents=True)
    torch.manual_seed(0)
    model = build_model("resnet34", weights=None)
    spec = resolve_fold(demo, fold)
    torch.save({"model": model.state_dict(), "fold": fold, "seed": seed,
                "settings": dict(SETTINGS), "config": {"training_rois": spec.train_rois}},
               run / "final.pt")

    def no_labels(*a, **k):
        raise AssertionError("predict opened a label")

    real_load = np.load

    def guarded_load(file, *a, **k):
        if "labels" in Path(file).parts:
            raise AssertionError(f"predict opened {file}")
        return real_load(file, *a, **k)

    monkeypatch.setattr(Dataset, "label", no_labels)
    monkeypatch.setattr(np, "load", guarded_load)
    cache_root = tmp_path / "cache"
    assert predict.main(["--data", str(demo.path), "--fold", fold, "--seed", "0", "--out-root",
                         str(tmp_path / "runs"), "--cache-root", str(cache_root), "--device", "cpu"]) == 0
    monkeypatch.undo()
    out = cache_root / fold / "seed0"
    meta = json.loads((out / "meta.json").read_text())
    assert len(meta["entries"]) == 16 and sorted(meta["predict_rois"]) == sorted(spec.predict_rois)
    for key, e in meta["entries"].items():
        p = np.load(out / f"{key}.npy")
        assert p.dtype == np.float16 and p.shape == (64, 64)
        assert e["fraction_p50"] == pytest.approx(float((p.astype(np.float32) > 0.5).mean()))
        assert len(e["member_fraction_p50"]) == 8
    assert predict.cache_complete(str(demo.path), cache_root, tmp_path / "runs", fold, 0)
