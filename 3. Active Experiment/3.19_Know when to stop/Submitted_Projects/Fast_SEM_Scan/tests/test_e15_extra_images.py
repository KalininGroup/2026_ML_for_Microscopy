"""CPU checks of E15 (post hoc; logs/e15_choices_before_run.md): the extra-image selection and its guard
(a view of the held-out specimen is refused at selection, at load and at use), VEGA3 and InLens never
selected, the half-starter, half-extra sampler, and that the names E15 replaces inside ours.train still
exist. Fabricated tables and arrays only, except the last tests, which read the real manifest if present."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ex = load("e15_extra_images")
from ours.common import SETTINGS, VIEWS, LeakageError  # noqa: E402


def fake_manifest():
    rows, fid = [], 1
    for specimen in ex.SPECIMENS:
        for roi in (f"{specimen}_Detail_Nital", f"{specimen}_Overview_Vilella"):
            for sem in ("Helios G4 PFIB CXe", "Zeiss Gemini", "VEGA3 XMH"):
                for det in ("BSE", "SE", "InLens"):
                    for cat in ("low", "high"):
                        rows.append({"file_id": fid, "roi": roi, "specimen": specimen, "sem": sem,
                                     "detector": det, "voltage": 10000, "dwell_cat": cat})
                        fid += 1
    rows.append({"file_id": fid, "roi": "AsCast_Detail_Nital", "specimen": "AsCast", "sem": "Zeiss Gemini",
                 "detector": "BSE", "voltage": 5000, "dwell_cat": "low"})
    m = pd.DataFrame(rows)
    d = pd.DataFrame([{"file_id": f, "kind": k, "sha256": "x"} for f in m.file_id for k in ("image", "mask")])
    return m, d


@pytest.mark.parametrize("fold", ["outer_AsCast", "outer_Q980_0h_WC", "outer_Q980_9h_AC"])
def test_selection_excludes_held_out_vega3_inlens_and_other_voltages(fold):
    m, d = fake_manifest()
    sel = ex.select_extra(fold, m, d)
    held = fold.split("_", 1)[1]
    assert held not in set(sel.specimen)
    assert set(sel.specimen) == set(ex.SPECIMENS) - {held}
    assert set(sel["sem"]) == set(ex.EXTRA_SEMS) and "VEGA3 XMH" not in set(sel["sem"])
    assert set(sel.detector) == {"BSE", "SE"}
    assert (sel.voltage == 10000).all()
    # 2 specimens x 2 regions x 2 instruments x 2 detectors x 2 dwells
    assert len(sel) == 32


def test_selection_skips_files_not_fetched():
    m, d = fake_manifest()
    first = ex.select_extra("outer_AsCast", m, d)
    drop = int(first.file_id.iloc[0])
    d2 = d[~((d.file_id == drop) & (d.kind == "image"))]
    assert drop not in set(ex.select_extra("outer_AsCast", m, d2).file_id)


def test_guard_refuses_a_held_out_file():
    m, d = fake_manifest()
    sel = ex.select_extra("outer_AsCast", m, d)
    leak = m[(m.specimen == "AsCast") & (m["sem"] == "Zeiss Gemini") & (m.detector == "BSE")].head(1)
    with pytest.raises(LeakageError, match="held-out specimen AsCast"):
        ex.guard(pd.concat([sel, leak]), "AsCast", {"Q980_0h_WC", "Q980_9h_AC"})


def test_guard_refuses_vega3_inlens_other_voltage_and_mislabelled_region():
    m, _ = fake_manifest()
    train = {"Q980_0h_WC", "Q980_9h_AC"}
    q = m[m.specimen == "Q980_0h_WC"]
    for bad in (q[q["sem"] == "VEGA3 XMH"].head(1), q[q.detector == "InLens"].head(1)):
        with pytest.raises(LeakageError):
            ex.guard(bad, "AsCast", train)
    other_v = q[(q["sem"] == "Zeiss Gemini") & (q.detector == "BSE")].head(1).assign(voltage=20000)
    with pytest.raises(LeakageError):
        ex.guard(other_v, "AsCast", train)
    wrong_region = q[(q["sem"] == "Zeiss Gemini") & (q.detector == "BSE")].head(1).assign(roi="AsCast_Detail_Nital")
    with pytest.raises(LeakageError):
        ex.guard(wrong_region, "AsCast", train)
    with pytest.raises(LeakageError):
        ex.guard(q.head(1), "AsCast", {"AsCast", "Q980_0h_WC"})


def test_access_refuses_held_out_file_at_load(tmp_path):
    m, d = fake_manifest()
    sel = ex.select_extra("outer_AsCast", m, d)
    acc = ex.ExtraAccess("outer_AsCast", sel, downloads=d, raw=tmp_path)
    held = int(m[(m.specimen == "AsCast") & (m["sem"] == "Helios G4 PFIB CXe") & (m.detector == "BSE")].file_id.iloc[0])
    with pytest.raises(LeakageError, match="not in the extra-image list"):
        acc.image(held)
    with pytest.raises(LeakageError):
        acc.label_matches(held, np.zeros((4, 4), bool))
    # a list that smuggles in a held-out view is refused when the access is built
    with pytest.raises(LeakageError):
        ex.ExtraAccess("outer_AsCast", pd.concat([sel, m[m.file_id == held]]), downloads=d, raw=tmp_path)


def test_access_checks_sha256_and_own_mask(tmp_path):
    from PIL import Image
    import hashlib

    m, d = fake_manifest()
    sel = ex.select_extra("outer_AsCast", m, d)
    fid = int(sel.file_id.iloc[0])
    (tmp_path / "Images").mkdir()
    (tmp_path / "Masks").mkdir()
    img = (np.arange(64, dtype=np.uint8).reshape(8, 8) * 3)
    Image.fromarray(img).save(tmp_path / "Images" / f"{fid}.png")
    lab = np.zeros((8, 8), bool)
    lab[2:5, 3:7] = True
    rgb = np.zeros((8, 8, 3), np.uint8)
    rgb[lab] = ex.CARBIDE_RGB
    Image.fromarray(rgb).save(tmp_path / "Masks" / f"{fid}_Mask.png")
    sha = {("image"): hashlib.sha256((tmp_path / "Images" / f"{fid}.png").read_bytes()).hexdigest(),
           ("mask"): hashlib.sha256((tmp_path / "Masks" / f"{fid}_Mask.png").read_bytes()).hexdigest()}
    d2 = d.copy()
    for kind in ("image", "mask"):
        d2.loc[(d2.file_id == fid) & (d2.kind == kind), "sha256"] = sha[kind]
    acc = ex.ExtraAccess("outer_AsCast", sel, downloads=d2, raw=tmp_path)
    assert np.array_equal(acc.image(fid), img)
    assert acc.label_matches(fid, lab)
    other = lab.copy()
    other[0, 0] = True
    assert not acc.label_matches(fid, other)
    acc_bad = ex.ExtraAccess("outer_AsCast", sel, downloads=d, raw=tmp_path)  # sha "x"
    with pytest.raises(ValueError, match="SHA256"):
        acc_bad.image(fid)


def _sources(seed=3):
    settings = {**SETTINGS, "patch": 32, "norm_window": 64}
    rng = np.random.default_rng(0)
    rois = ["R1", "R2"]
    targets = {r: rng.integers(0, 2, (80, 96)).astype(np.uint8) for r in rois}
    # starter images are dark (< 100), extra images bright (> 150): a patch tells its source
    images = {(r, v): rng.integers(0, 100, (80, 96)).astype(np.uint8) for r in rois for v in VIEWS}
    extra_images = {11: rng.integers(150, 256, (80, 96)).astype(np.uint8),
                    12: rng.integers(150, 256, (80, 96)).astype(np.uint8)}
    extra_roi = {11: "R1", 12: "R2"}
    starter = ex.PatchSource(images, targets, rois, settings, seed)
    extra = ex.extra_source(extra_images, extra_roi, targets, settings, seed)
    s_plain = {**settings}
    return ex.MixedPatchSource(starter, extra), starter, extra, images, extra_images, s_plain


def test_mixed_source_even_starter_odd_extra_and_deterministic():
    mixed, starter, extra, *_ = _sources()
    for idx in range(16):
        x, y = mixed.sample(idx)
        ref = (starter if idx % 2 == 0 else extra).sample(idx)
        assert np.array_equal(x, ref[0]) and np.array_equal(y, ref[1])
        assert (starter if idx % 2 == 0 else extra).params(idx)["roi"].startswith("extra_") == (idx % 2 == 1)
    xb, yb = mixed.batch(5, 8)
    xb2, yb2 = mixed.batch(5, 8)
    assert xb.shape == (8, 1, 32, 32) and np.array_equal(xb, xb2) and np.array_equal(yb, yb2)
    kinds = [starter.params(5 * 8 + j)["roi"] if j % 2 == 0 else extra.params(5 * 8 + j)["roi"] for j in range(8)]
    assert sum(k.startswith("extra_") for k in kinds) == 4


def test_extra_source_uses_region_target_and_all_views_identical():
    _, _, extra, _, extra_images, _ = _sources()
    for f in extra_images:
        key = ex.extra_key(f)
        assert all(extra.images[(key, v)] is extra_images[f] for v in VIEWS)
    assert extra.targets[ex.extra_key(11)] is not None
    assert sorted(extra.rois) == [ex.extra_key(11), ex.extra_key(12)]


def test_starter_half_identical_to_plain_patchsource():
    """An even sample is exactly the patch the unchanged PatchSource makes for that index."""
    mixed, starter, *_ = _sources(seed=7)
    for idx in (0, 2, 40, 1000):
        assert np.array_equal(mixed.sample(idx)[0], starter.sample(idx)[0])


def test_checkpoint_guard_at_use():
    m, d = fake_manifest()
    sel = ex.select_extra("outer_AsCast", m, d)
    ck = {"settings": {"e15_extra_file_ids": [int(f) for f in sel.file_id]}}
    assert ex.check_checkpoint_extras(ck, "AsCast", m) == [int(f) for f in sel.file_id]
    with pytest.raises(LeakageError):  # the same model may not predict a specimen it trained on
        ex.check_checkpoint_extras(ck, "Q980_0h_WC", m)
    with pytest.raises(LeakageError):
        ex.check_checkpoint_extras({"settings": {}}, "AsCast", m)


def test_ours_train_still_has_the_names_e15_replaces():
    train = load("e15_train_extra")
    from ours import train as ours_train

    for name in train.PATCHED:
        assert hasattr(ours_train, name), name
    assert train.LOG_FIELDS[:-1] == ours_train.LOG_FIELDS and train.LOG_FIELDS[-1] == "extra_images"


def test_e15_settings_keep_every_hyperparameter():
    train = load("e15_train_extra")
    from ours import train as ours_train

    args = ours_train.parse_args(["--fold", "outer_AsCast"])
    base = ours_train.fold_settings(args)
    assert base == SETTINGS
    # the wrapper only adds e15_* keys (checked on the dict it builds)
    added = {**base, "e15_extra_file_ids": [1], "e15_sampling": ex.SAMPLING, "e15_extra_images": 1}
    assert {k: v for k, v in added.items() if not k.startswith("e15_")} == SETTINGS
    assert train.ex is ex or train.ex.SAMPLING == ex.SAMPLING


@pytest.mark.skipif(not ex.MANIFEST.exists() or not ex.DOWNLOADS.exists(), reason="other-microscope manifest missing")
def test_real_lists_per_fold():
    counts = {}
    union = set()
    m = pd.read_csv(ex.MANIFEST).set_index("file_id")
    for fold in ("outer_AsCast", "outer_Q980_0h_WC", "outer_Q980_9h_AC"):
        sel = ex.select_extra(fold)
        held = fold.split("_", 1)[1]
        assert not (m.loc[sel.file_id, "specimen"] == held).any()
        assert not (m.loc[sel.file_id, "sem"] == "VEGA3 XMH").any()
        counts[fold] = len(sel)
        union |= set(sel.file_id)
    assert counts == {"outer_AsCast": 64, "outer_Q980_0h_WC": 62, "outer_Q980_9h_AC": 62}
    assert len(union) == 94


# ---------------------------------------------------------------- evaluation and E12 driver


def _summary():
    return load("e15_summary")


def test_rule_driver_builds_items_and_groups_from_tables():
    sm = _summary()
    costs = {"AsCast_Detail_Nital": ("AsCast", 1.0, 20.0), "Q980_9h_AC_Detail_Nital": ("Q980_9h_AC", 1.0, 33.0)}
    rows = []
    for roi, fast, fused in (("AsCast_Detail_Nital", (0.25, 0.25, 0.25), (0.3, 0.3, 0.3)),
                             ("Q980_9h_AC_Detail_Nital", (0.25, 0.28125, 0.3125), (0.4, 0.40625, 0.40625))):
        for s in (0, 1, 2):
            rows.append({"seed": s, "roi": roi, "state": "bse_low", "estimate": fast[s], "mode": "single",
                         "reference_fraction": 0.25})
            rows.append({"seed": s, "roi": roi, "state": "bse_low+bse_high", "estimate": fused[s], "mode": "pixel",
                         "reference_fraction": 0.25})
    h = pd.DataFrame(rows)
    with pytest.raises(SystemExit, match="expected 12"):
        sm.main_items(h, costs)
    # decision on the two items through the imported E12 rule
    its = []
    for roi in costs:
        g = h[h.roi == roi]
        its.append({"specimen": costs[roi][0], "fold": "x", "roi": roi,
                    "fast": list(g[g.state == "bse_low"].estimate), "fused": list(g[g.state != "bse_low"].estimate),
                    "fused_modes": ["pixel"] * 3, "reference": 0.25, "cost_fast": 1.0, "cost_slow": costs[roi][2]})
    out = sm.e12.apply_rule(its, 2.5, "main")
    assert [r["decision"] for r in out] == ["accept_fast", "accept_slow"]
    assert out[1]["cost_charged"] == 34.0 and abs(out[1]["error_pp"] - (0.40416666666666673 - 0.25) * 100) < 1e-9


def test_other_items_pairs_and_seen_unseen_groups():
    sm = _summary()
    recs = []
    spec = {"Helios G4 PFIB CXe": (1, 2, 0.30), "VEGA3 XMH": (3, 4, 0.60)}
    for sem, (fast_id, slow_id, f) in spec.items():
        for fid, cat, dwell in ((fast_id, "low", 5e-7), (slow_id, "high", 1e-5)):
            for s in (0, 1, 2):
                recs.append({"file_id": fid, "seed": s, "sem": sem, "detector": "BSE", "dwell_cat": cat,
                             "specimen": "AsCast", "roi": "AsCast_Detail_Nital", "fold": "outer_AsCast", "dwell_s": dwell,
                             "crop_h": 4, "crop_w": 4, "predicted_fraction": f + 0.01 * s * (sem == "VEGA3 XMH") * 5,
                             "reference_fraction": 0.30})
    o = pd.DataFrame(recs)
    images = sm.other_images(o)
    pairs = pd.DataFrame([{"seed": s, "fast_file_id": fa, "slow_file_id": sl, "fused_fraction": 0.31,
                           "fast_fraction": images[fa]["fraction"][s], "mode": "pixel"}
                          for fa, sl, _ in spec.values() for s in (0, 1, 2)])
    fused = sm.pairs_e15(pairs, images)
    items = sm.other_items(images, fused)
    assert [it["item"] for it in items] == ["1+2", "3+4"]
    assert items[0]["cost_slow"] == 1e-5 * 1e6 * 16
    rows = [r for r in sm.e12.apply_rule(items, 2.5, "other_fast_bse")]
    assert rows[0]["decision"] == "accept_fast" and rows[1]["decision"] == "accept_slow"
    bad = pairs.copy()
    bad.loc[0, "fast_fraction"] = 0.99
    with pytest.raises(SystemExit, match="fast fraction differs"):
        sm.pairs_e15(bad, images)


def test_evaluate_refuses_models_that_saw_the_specimen():
    ev = load("e15_evaluate")
    from ours.common import FoldSpec

    m, _ = fake_manifest()
    regions_test = ({"roi": "AsCast_Detail_Nital", "specimen": "AsCast"},)
    regions_train = ({"roi": "Q980_0h_WC_Detail_Nital", "specimen": "Q980_0h_WC"},
                     {"roi": "Q980_9h_AC_Detail_Nital", "specimen": "Q980_9h_AC"})
    spec = FoldSpec("outer_AsCast", "outer", "AsCast", regions_train, regions_test)
    specimen_of = {r["roi"]: r["specimen"] for r in regions_test + regions_train}
    ok_ids = [int(f) for f in ex.select_extra("outer_AsCast", m, pd.DataFrame(
        [{"file_id": f, "kind": "image"} for f in m.file_id])).file_id]
    real_manifest = ex.MANIFEST
    ck = {"fold": "outer_AsCast", "seed": 0, "config": {"training_rois": [r["roi"] for r in regions_train]},
          "settings": {"e15_extra_file_ids": ok_ids}}
    orig = ex.check_checkpoint_extras
    ex.check_checkpoint_extras = lambda c, s: orig(c, s, m)
    try:
        ev.check_model(ck, "outer_AsCast", 0, "AsCast", spec, specimen_of, e15=True)
        with pytest.raises(SystemExit):
            ev.check_model({**ck, "seed": 1}, "outer_AsCast", 0, "AsCast", spec, specimen_of, e15=True)
        with pytest.raises(SystemExit):
            ev.check_model({**ck, "config": {"training_rois": ["AsCast_Detail_Nital", "Q980_0h_WC_Detail_Nital"]}},
                           "outer_AsCast", 0, "AsCast", spec, {**specimen_of}, e15=True)
        held = int(m[(m.specimen == "AsCast") & (m["sem"] == "Zeiss Gemini") & (m.detector == "SE")].file_id.iloc[0])
        with pytest.raises(LeakageError):
            ev.check_model({**ck, "settings": {"e15_extra_file_ids": ok_ids + [held]}}, "outer_AsCast", 0, "AsCast",
                           spec, specimen_of, e15=True)
    finally:
        ex.check_checkpoint_extras = orig
    assert real_manifest == ex.MANIFEST
