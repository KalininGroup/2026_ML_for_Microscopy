"""CPU checks of E16 (post hoc; logs/e16_choices_before_run.md): painted carbide shells in BSE training
patches. The label and target never change, nothing outside the label changes, the painted share follows f,
unpainted samples are exactly PatchSource's, painted samples keep PatchSource's geometry and target, SE is
never painted, determinism, the held-out guard, nothing painted when the matrix is darker, the names E16
replaces in ours.train, the model guard at evaluation and the fixed verdict. Fabricated arrays only."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sh = load("e16_shells")
from ours.augment import PatchSource, stream_sync, stream_threads  # noqa: E402
from ours.common import SETTINGS, VIEWS, LeakageError, TrainingAccess, resolve_fold, training_target  # noqa: E402

SETTINGS_SMALL = {**SETTINGS, "patch": 48, "norm_window": 96}
BSE = ("bse_low", "bse_high")


def blobs(shape, seed, q=0.62, sigma=6):
    field = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=shape), sigma)
    return field > np.quantile(field, q)


def fake(seed=0, matrix_bright=True, shape=(150, 170)):
    rng = np.random.default_rng(seed)
    rois = ["R1", "R2"]
    labels = {r: blobs(shape, seed + i) for i, r in enumerate(rois)}
    targets = {r: training_target(labels[r], SETTINGS["band_radius_px"]) for r in rois}
    images = {}
    for r in rois:
        for v in VIEWS:
            hi, lo = (185.0, 90.0) if matrix_bright else (90.0, 185.0)
            base = np.where(labels[r], lo, hi) if v in BSE else np.where(labels[r], 200.0, 120.0)
            images[(r, v)] = np.clip(base + rng.normal(0, 8, shape), 0, 255).astype(np.uint8)
    return images, targets, labels, rois


def sources(seed=3, shell=sh.SHELL, **kw):
    images, targets, labels, rois = fake(**kw)
    plain = PatchSource(images, targets, rois, SETTINGS_SMALL, seed)
    shell_src = sh.ShellPatchSource(images, targets, rois, SETTINGS_SMALL, seed, labels=labels, shell=shell)
    return shell_src, plain, images, targets, labels


def painted_indices(src, n=300):
    return [i for i in range(n) if src.decide(i) is not None]


# ---------------------------------------------------------------- painting itself


def window_case(seed=1, shape=(128, 128)):
    lab = blobs(shape, seed)
    rng = np.random.default_rng(seed)
    win = np.clip(np.where(lab, 90.0, 185.0) + rng.normal(0, 6, shape), 0, 255).astype(np.uint8)
    m = sh.region_maps(lab)
    grid = rng.uniform(0.2, 1.8, sh.grid_shape(*shape, 32))
    return win, lab, m, sh.make_field(grid, *shape, 0.2, 1.8)


@pytest.mark.parametrize("f", [0.2, 0.5, 0.8, 0.99])
def test_outside_label_untouched_and_painted_share_close_to_f(f):
    win, lab, m, field = window_case()
    out, info = sh.paint_window(win, lab, m.depth, m.core, m.matrix, f, 0.7, field)
    assert info["painted"] and out.dtype == np.uint8 and out.shape == win.shape
    assert np.array_equal(out[~lab], win[~lab])
    assert abs(info["shell_share"] - f) < 0.01 and abs(info["weight_share"] - f) < 0.03
    raised = (out.astype(int) - win.astype(int)) >= info["delta"] / 2  # pixels that became shell
    assert not raised[~lab].any()
    assert abs(raised[lab].mean() - f) < 0.03


def test_brightness_is_a_constant_shift_with_about_one_pixel_ramp():
    win, lab, m, field = window_case(seed=2)
    out, info = sh.paint_window(win, lab, m.depth, m.core, m.matrix, 0.5, 0.6, field)
    expect = 0.6 * (info["matrix_median"] - info["carbide_median"])
    assert info["delta"] == pytest.approx(expect)
    change = out.astype(float) - win.astype(float)
    full = np.abs(change - np.rint(expect)) <= 1
    partial = (change > 1) & (change < expect - 1)
    # most of the shell is shifted by the full constant; the partial ramp is a thin line at the core edge
    assert full[lab & (change > 1)].mean() > 0.8
    assert partial.sum() < 0.12 * lab.sum()
    # noise kept: the shell's spread equals the original spread there
    shell = lab & full
    assert np.std(out[shell].astype(float)) == pytest.approx(np.std(win[shell].astype(float)), rel=0.05)


def test_nothing_painted_when_matrix_is_darker():
    win, lab, m, field = window_case(seed=3)
    inverted = (255 - win).astype(np.uint8)
    out, info = sh.paint_window(inverted, lab, m.depth, m.core, m.matrix, 0.6, 0.9, field)
    assert not info["painted"] and out is inverted
    src, plain, *_ = sources(matrix_bright=False)
    for idx in painted_indices(src, 120):
        x, y = src.sample(idx)
        x0, y0 = plain.sample(idx)
        assert np.array_equal(x, x0) and np.array_equal(y, y0)


def test_image_border_is_not_a_carbide_edge():
    lab = np.zeros((40, 60), bool)
    lab[:, :30] = True  # carbide touching three image borders
    m = sh.region_maps(lab)
    assert m.depth[0, 0] == 30 and m.depth[20, 29] == 1 and m.depth[0, 29] == 1
    assert (m.depth[~lab] == 0).all()


def test_median_and_field():
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 1000, 1001):
        v = rng.integers(0, 256, n).astype(np.uint8)
        assert sh.median_u8(v) == np.median(v)
    grid = rng.uniform(0.2, 1.8, sh.grid_shape(1024, 1024, 128))
    assert grid.shape == (9, 9)
    f = sh.make_field(grid, 1024, 1024, 0.2, 1.8)
    assert f.shape == (1024, 1024) and f.min() >= 0.2 and f.max() <= 1.8 and f.max() / f.min() > 3


# ---------------------------------------------------------------- the patch source


def test_unpainted_samples_bit_identical_to_patchsource():
    src, plain, *_ = sources()
    painted = set(painted_indices(src))
    assert 0 < len(painted) < 300
    for idx in range(300):
        assert src.params(idx).keys() == plain.params(idx).keys()
        if idx in painted:
            continue
        x, y = src.sample(idx)
        x0, y0 = plain.sample(idx)
        assert np.array_equal(x, x0) and np.array_equal(y, y0) and x.dtype == x0.dtype


def test_painting_rate_and_se_never_painted():
    src, plain, *_ = sources()
    n = 2000
    views = [src.params(i)["view"] for i in range(n)]
    dec = [src.decide(i) is not None for i in range(n)]
    assert not any(d for d, v in zip(dec, views) if v.startswith("se"))
    rate = np.mean([d for d, v in zip(dec, views) if v in BSE])
    assert 0.45 < rate < 0.55
    for idx in [i for i, v in enumerate(views[:200]) if v.startswith("se")]:
        x, y = src.sample(idx)
        x0, y0 = plain.sample(idx)
        assert np.array_equal(x, x0) and np.array_equal(y, y0)


def test_painted_samples_same_geometry_and_target_as_patchsource():
    src, plain, *_ = sources()
    idxs = painted_indices(src)
    differs = 0
    for idx in idxs:
        x, y = src.sample(idx)
        x0, y0 = plain.sample(idx)
        assert np.array_equal(y, y0) and x.shape == x0.shape and x.dtype == x0.dtype
        differs += not np.array_equal(x, x0)
    assert differs > 0.8 * len(idxs)
    # brightness 0: the painted path (window copy, shifted crop) must give PatchSource's sample bit for bit
    zero, plain2, *_ = sources(shell={**sh.SHELL, "t_min": 0.0, "t_max": 0.0})
    for idx in idxs:
        p = zero.params(idx)
        _, info = zero.paint(p, zero.decide(idx, p))
        assert info["painted"]
        x, y = zero.sample(idx)
        x0, y0 = plain2.sample(idx)
        assert np.array_equal(x, x0) and np.array_equal(y, y0)


def test_label_target_and_images_never_change():
    src, plain, images, targets, labels = sources()
    copies = ({k: v.copy() for k, v in images.items()}, {k: v.copy() for k, v in targets.items()},
              {k: v.copy() for k, v in labels.items()})
    for idx in painted_indices(src, 200):
        src.sample(idx)
    for before, now in zip(copies, (src.images, src.targets, labels)):
        assert all(np.array_equal(before[k], now[k]) for k in before)
    for roi in src.rois:
        assert np.array_equal(src.maps[roi].lab, labels[roi])
        assert np.array_equal(training_target(src.maps[roi].lab, SETTINGS["band_radius_px"]), targets[roi])


def test_deterministic_across_instances_and_threads():
    a, *_ = sources(seed=5)
    b, *_ = sources(seed=5)
    for idx in painted_indices(a, 60)[:10]:
        xa, ya = a.sample(idx)
        xb, yb = b.sample(idx)
        assert np.array_equal(xa, xb) and np.array_equal(ya, yb)
        assert np.array_equal(a.sample(idx)[0], xa)
    sync = list(stream_sync(a, 8, 0, 6))
    thr = list(stream_threads(b, 8, 0, 6, threads=6))
    for (s1, x1, y1), (s2, x2, y2) in zip(sync, thr):
        assert s1 == s2 and np.array_equal(x1, x2) and np.array_equal(y1, y2)


def test_other_seed_other_painting():
    a, *_ = sources(seed=5)
    c, *_ = sources(seed=6)
    assert painted_indices(a, 100) != painted_indices(c, 100)


# ---------------------------------------------------------------- guards


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    from reliable_sem.core import Dataset
    from reliable_sem.demo import make_demo

    path = tmp_path_factory.mktemp("demo16")
    make_demo(path, side=64)
    return Dataset(path)


def test_held_out_region_refused(demo):
    spec = resolve_fold(demo, "outer_synthetic_0")
    access = TrainingAccess(demo, spec)
    with pytest.raises(LeakageError):
        sh.load_shell_labels(access, ["synthetic_0_0"])
    with pytest.raises(LeakageError):
        sh.load_shell_labels(access, spec.train_rois + ["synthetic_0_3"])
    labels = sh.load_shell_labels(TrainingAccess(demo, spec), spec.train_rois)
    assert sorted(labels) == sorted(spec.train_rois) and all(v.dtype == bool for v in labels.values())
    images = {(r, v): demo.image(r, v) for r in spec.train_rois for v in VIEWS}
    targets = {r: training_target(labels[r], 2) for r in spec.train_rois}
    settings = {**SETTINGS, "patch": 32, "norm_window": 48}
    src = sh.ShellPatchSource(images, targets, spec.train_rois, settings, 0, labels=labels)
    assert set(src.maps) == set(spec.train_rois)
    missing = {k: v for k, v in labels.items() if k != spec.train_rois[0]}
    with pytest.raises(LeakageError):
        sh.ShellPatchSource(images, targets, spec.train_rois, settings, 0, labels=missing)
    swapped = {**labels, spec.train_rois[0]: labels[spec.train_rois[1]]}
    with pytest.raises(ValueError, match="training target"):
        sh.ShellPatchSource(images, targets, spec.train_rois, settings, 0, labels=swapped)


def test_ours_train_still_has_the_names_e16_replaces():
    train = load("e16_train")
    from ours import train as ours_train

    for name in train.PATCHED:
        assert hasattr(ours_train, name), name
    assert train.LOG_FIELDS[:-1] == ours_train.LOG_FIELDS and train.LOG_FIELDS[-1] == "shells"
    args = ours_train.parse_args(["--fold", "outer_AsCast"])
    assert ours_train.fold_settings(args) == SETTINGS


def test_shell_settings_match_the_design():
    s = sh.SHELL
    assert (s["p"], s["f_min"], s["f_max"], s["t_min"], s["t_max"]) == (0.5, 0.20, 0.99, 0.30, 0.95)
    assert s["views"] == ["bse_low", "bse_high"] and sh.RNG_TAG == 16


def test_evaluation_guard_needs_e16_settings():
    ev16 = load("e16_evaluate")
    from ours.common import FoldSpec

    test = ({"roi": "AsCast_Detail_Nital", "specimen": "AsCast"},)
    train = ({"roi": "Q980_0h_WC_Detail_Nital", "specimen": "Q980_0h_WC"},
             {"roi": "Q980_9h_AC_Detail_Nital", "specimen": "Q980_9h_AC"})
    spec = FoldSpec("outer_AsCast", "outer", "AsCast", train, test)
    specimen_of = {r["roi"]: r["specimen"] for r in test + train}
    ck = {"fold": "outer_AsCast", "seed": 0, "config": {"training_rois": [r["roi"] for r in train]},
          "settings": {**SETTINGS, "e16_shells": sh.SHELL}}
    ev16.check_model_e16.e16 = True
    ev16.check_model_e16(ck, "outer_AsCast", 0, "AsCast", spec, specimen_of, e15=True)
    with pytest.raises(SystemExit):
        ev16.check_model_e16({**ck, "settings": SETTINGS}, "outer_AsCast", 0, "AsCast", spec, specimen_of, e15=False)
    with pytest.raises(LeakageError):
        ev16.check_model_e16({**ck, "settings": {**ck["settings"], "e15_extra_file_ids": [1]}}, "outer_AsCast", 0,
                             "AsCast", spec, specimen_of, e15=False)
    with pytest.raises(SystemExit):
        ev16.check_model_e16({**ck, "config": {"training_rois": ["AsCast_Detail_Nital"]}}, "outer_AsCast", 0,
                             "AsCast", spec, specimen_of, e15=False)
    ev16.check_model_e16.e16 = False
    ev16.check_model_e16({**ck, "settings": SETTINGS}, "outer_AsCast", 0, "AsCast", spec, specimen_of, e15=False)
    with pytest.raises(SystemExit):
        ev16.check_model_e16(ck, "outer_AsCast", 0, "AsCast", spec, specimen_of, e15=False)


# ---------------------------------------------------------------- the fixed reading


def fake_e1(shift=None):
    rois = [f"{sp}_{k}_{e}" for sp in ("AsCast", "Q980_0h_WC", "Q980_9h_AC") for k in ("Detail", "Overview")
            for e in ("Nital", "Vilella")]
    base = {r: 2.0 for r in rois}
    base["Q980_9h_AC_Overview_Nital"], base["Q980_9h_AC_Overview_Vilella"] = -4.69, -4.00
    shift = shift or {}
    rows = []
    for s in (0, 1, 2):
        for r in rois:
            se = base[r] + shift.get(r, 0.0)
            rows.append({"seed": s, "roi": r, "view": "bse_low", "specimen": r.rsplit("_", 2)[0],
                         "signed_error_pp": se, "error_pp": abs(se)})
    return pd.DataFrame(rows)


def test_verdict_follows_the_fixed_reading():
    s16 = load("e16_summary")
    starter = fake_e1()
    ov = {"Q980_9h_AC_Overview_Nital": 3.0, "Q980_9h_AC_Overview_Vilella": 2.0}
    assert s16.verdict(fake_e1(ov), starter)["verdict"] == "helped"
    harm = {**ov, "AsCast_Detail_Nital": 2.5}
    v = s16.verdict(fake_e1(harm), starter)
    assert v["verdict"] == "mixed" and not v["no_field_worse_by_more_than_2"]
    one = {"Q980_9h_AC_Overview_Nital": 3.0}
    assert s16.verdict(fake_e1(one), starter)["verdict"] == "mixed"
    worse = {"Q980_9h_AC_Overview_Nital": -1.0, "AsCast_Overview_Nital": 8.0}  # mean 3.14 pp, Overview farther
    assert s16.verdict(fake_e1(worse), starter)["verdict"] == "did not help"
    with pytest.raises(SystemExit):
        s16.verdict(fake_e1(ov).iloc[:-1], starter)
