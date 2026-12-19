"""CPU checks of scripts/e18_rescan.py (E18, post hoc; logs/e18_choices_before_run.md) on fabricated images, maps
and numbers only (no data, label, cache or model): window positions and cost, registration, the two slow-window
readers, the paired difference D and its standard error, the decision and its charges, the metrics, the random
control, the pilot's choice rules, the path and checkpoint guards, and the main stage end to end with a fake model."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


r = load("e18_rescan")


def texture(n=1100, seed=0, sigma=4.0):
    """Two-phase uint8 image: light blobs (200) on a dark matrix (60)."""
    import cv2

    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(size=(n, n)).astype(np.float32), (0, 0), sigma)
    return np.where(noise > np.quantile(noise, 0.7), 200, 60).astype(np.uint8)


def pointwise_predict(x_norm):
    """A fake model: carbide where the normalised grey level is above zero."""
    return (1.0 / (1.0 + np.exp(-8.0 * np.asarray(x_norm, np.float32)))).astype(np.float16)


# ---------------------------------------------------------------- windows and cost


@pytest.mark.parametrize("layout,k,s", [("4x160", 4, 160), ("4x192", 4, 192), ("9x128", 9, 128), ("4x256", 4, 256)])
@pytest.mark.parametrize("margin", [0, 32])
def test_layout_geometry(layout, k, s, margin):
    ws = r.make_layout(layout, margin)
    assert len(ws) == k
    for w in ws:
        y0, y1, x0, x1 = w.scored
        assert (y1 - y0, x1 - x0) == (s, s)
        assert w.scanned == (y0 - margin, y1 + margin, x0 - margin, x1 + margin)
        assert min(w.scanned) - r.MAX_SHIFT >= 0 and max(w.scanned) + r.MAX_SHIFT <= r.CROP
    boxes = [w.scored for w in ws]  # scored boxes never overlap
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]
    assert r.scanned_pixels(ws) == k * (s + 2 * margin) ** 2


def test_grid_centres_and_costs():
    assert r.grid_centres(2) == [256, 768]
    assert r.grid_centres(3) == [171, 512, 853]
    ws = r.make_layout("4x160", 32)
    assert r.window_cost(1e-05, ws) == pytest.approx(10 * 4 * 224 ** 2)
    # 4x160 with a 32 px margin is 19.1 % of a full slow scan: 6.4 fast Nital scans, 3.8 fast Vilella scans
    assert 10 * r.scanned_pixels(ws) / (0.3 * 1024 ** 2) == pytest.approx(6.38, abs=0.01)
    assert set(r.CONFIGS) == {f"{a}/{b}" for a in r.LAYOUTS for b in r.READERS}


def test_box_refuses_to_leave_the_array():
    a = np.zeros((10, 10))
    assert r.box(a, (2, 4, 2, 4), 1, -1).shape == (2, 2)
    with pytest.raises(ValueError):
        r.box(a, (0, 4, 0, 4), -1, 0)


# ---------------------------------------------------------------- registration


@pytest.mark.parametrize("dy,dx", [(0, 0), (5, -3), (-14, 9)])
def test_register_recovers_a_known_shift(dy, dx):
    base = texture()
    o = 38
    fast = base[o:o + 1024, o:o + 1024].astype(np.float32)
    fast = np.clip(fast + np.random.default_rng(1).normal(0, 40, fast.shape), 0, 255).astype(np.uint8)  # noisy fast
    slow = base[o + dy:o + dy + 1024, o + dx:o + dx + 1024]  # slow (y, x) lies on fast (y + dy, x + dx)
    s = r.register(fast, slow, r.make_layout("4x160", 32))
    assert (s["dy"], s["dx"], s["ok"]) == (dy, dx, True)
    assert s["peak"] > 0.5


def test_register_fails_safe_on_a_flat_image():
    flat = np.full((1024, 1024), 120, np.uint8)
    s = r.register(flat, flat, r.make_layout("4x160", 32))
    assert (s["dy"], s["dx"], s["ok"]) == (0, 0, False)


# ---------------------------------------------------------------- readers


def test_pool_inputs_use_pooled_statistics():
    slow = texture()[:1024, :1024]
    ws = r.make_layout("9x128", 32)
    xs = r.pool_inputs(slow, ws)
    allpix = np.concatenate([x.ravel() for x in xs])
    assert allpix.mean() == pytest.approx(0.0, abs=1e-5)
    assert allpix.std() == pytest.approx(1.0, abs=1e-4)
    assert all(x.shape == (192, 192) for x in xs)


def test_paste_composite_places_matched_slow_pixels():
    fast = texture(seed=2)[:1024, :1024]
    ws = r.make_layout("4x160", 0)
    shift = {"dy": 0, "dx": 0}
    assert np.array_equal(r.paste_composite(fast, fast, ws, shift), fast)  # slow = fast: nothing changes
    slow = (fast.astype(np.int32) // 2 + 10).astype(np.uint8)  # affine copy: the map back is exact
    assert np.array_equal(r.paste_composite(fast, slow, ws, shift), fast)
    shift = {"dy": 3, "dx": -2}
    other = np.full_like(fast, 77)
    other[100:900, 100:900] = slow[100:900, 100:900]
    comp = r.paste_composite(other, slow, ws, shift)
    w = ws[0]
    pasted = r.box(comp, w.scanned, 3, -2)
    assert pasted.std() > 0 and not np.array_equal(comp, other)
    outside = comp.copy()
    for w in ws:
        y0, y1, x0, x1 = w.scanned
        outside[y0 + 3:y1 + 3, x0 - 2:x1 - 2] = other[y0 + 3:y1 + 3, x0 - 2:x1 - 2]
    assert np.array_equal(outside, other)  # only the windows change


def test_window_fractions_on_fabricated_maps():
    ws = r.make_layout("4x160", 32)
    fast = np.zeros((1024, 1024), np.float16)
    slow = np.zeros((1024, 1024), np.float16)
    y0, y1, x0, x1 = ws[0].scored
    slow[y0:y0 + 80, x0:x1] = 0.9  # half of window 0 is carbide on the slow map
    fast[y0 + 2:y0 + 2 + 40, x0 + 1:x1 + 1] = 0.9  # a quarter on the fast map, read at the shift (2, 1)
    shift = {"dy": 2, "dx": 1}
    assert r.crop_slow_fractions(slow, ws) == [0.5, 0.0, 0.0, 0.0]
    assert r.fast_window_fractions(fast, ws, shift) == [0.25, 0.0, 0.0, 0.0]
    wm = [np.zeros((224, 224), np.float16) for _ in ws]
    wm[1][32:32 + 160, 32:32 + 16] = 0.8
    wm[1][:32, :] = 0.8  # the margin is never scored
    assert r.pool_slow_fractions(wm, ws, 32) == [0.0, 0.1, 0.0, 0.0]
    assert r.paste_slow_fractions(fast, ws, shift) == [0.25, 0.0, 0.0, 0.0]
    assert r.frac(np.array([0.5, 0.501, 0.6], np.float32)) == pytest.approx(2 / 3)  # strictly above 0.5


def test_real_reader_paste_is_exact_when_slow_equals_fast():
    img = texture(seed=3)[:1024, :1024]
    full = pointwise_predict(r.normalise_whole(img))
    for config in ("4x160/paste-0", "9x128/paste-32"):
        ws, _, _ = r.parse_config(config)
        shift = r.register(img, img, ws)
        slow_w = r.real_slow_fractions(pointwise_predict, img, img, config, shift)
        assert slow_w == r.fast_window_fractions(full, ws, shift)
    # pool reader on a two-level image: carbide = light pixels whatever the pooled statistics
    ws, _, _ = r.parse_config("4x192/pool-32")
    slow_w = r.real_slow_fractions(pointwise_predict, img, img, "4x192/pool-32", {"dy": 0, "dx": 0})
    assert slow_w == [float(np.mean(r.box(img, w.scored) > 128)) for w in ws]


# ---------------------------------------------------------------- the rule


A, B = 0.25, 0.28125  # exact in binary: 3.125 pp apart


def test_rescan_difference_and_standard_error():
    slow_w = [[0.30, 0.20], [0.32, 0.22], [0.34, 0.24]]
    fast_w = [[0.30, 0.20], [0.30, 0.20], [0.30, 0.20]]
    d = r.rescan_difference(slow_w, fast_w)
    assert d["d_w"] == pytest.approx([2.0, 2.0])
    assert d["D_pp"] == pytest.approx(2.0)
    assert d["se_pp"] == pytest.approx(0.0, abs=1e-12)
    d = r.rescan_difference([[0.3, 0.1, 0.2, 0.2]] * 3, [[0.2, 0.2, 0.2, 0.2]] * 3)
    assert d["D_pp"] == pytest.approx(0.0, abs=1e-12)
    assert d["se_pp"] == pytest.approx(np.std([10, -10, 0, 0], ddof=1) / 2)


def test_decide_branches():
    agree, disagree = [A, A, A], [A, B, A]
    # range above tau: straight to the full slow scan (no rescan, D ignored)
    d = r.decide_e18(disagree, None, [0.3, 0.3, 0.3])
    assert (d["decision"], d["rescanned"], d["slow_scan"], d["accepted"]) == ("accept_slow", False, True, True)
    assert d["estimate"] == pytest.approx(0.3)
    d = r.decide_e18(disagree, None, [A, B, A])
    assert (d["decision"], d["accepted"]) == ("abstain", False)
    # range within tau: the rescan decides; |D| <= margin inclusive
    d = r.decide_e18(agree, 2.5, [0.9, 0.9, 0.9])
    assert (d["decision"], d["rescanned"], d["slow_scan"], d["estimate"]) == ("accept_fast_after_rescan", True, False, A)
    assert d["corrected_estimate"] == pytest.approx(A + 0.025)
    d = r.decide_e18(agree, -2.6, [0.3, 0.3, 0.3])
    assert (d["decision"], d["rescanned"], d["slow_scan"], d["accepted"]) == ("after_rescan_accept_slow", True, True, True)
    d = r.decide_e18(agree, 3.0, [A, B, A])
    assert (d["decision"], d["accepted"]) == ("after_rescan_abstain", False)
    d = r.decide_e18(agree, 3.0, None)
    assert (d["decision"], d["accepted"], d["slow_scan"]) == ("after_rescan_abstain_no_slow_image", False, False)
    with pytest.raises(ValueError):
        r.decide_e18(agree, None, [0.3] * 3)


def test_charges():
    assert r.charged_e18(1.0, 3.0, 33.0, False, False) == 1.0
    assert r.charged_e18(1.0, 3.0, 33.0, True, False) == 4.0
    assert r.charged_e18(1.0, 3.0, 33.0, True, True) == 37.0
    assert r.charged_e18(1.0, 3.0, 33.0, False, True) == 34.0


def items_fixture():
    """Four fabricated fields of two specimens, fast costs 1, window cost 2, slow cost 30."""
    base = {"cost_fast": 1.0, "cost_slow": 30.0, "cost_windows": 2.0, "d_w": None, "se_pp": None}
    return [
        {**base, "specimen": "S1", "roi": "a", "item": "a", "fast": [0.30] * 3, "final": [0.31] * 3, "D_pp": 0.5,
         "reference": 0.30},  # good, accepted after the rescan
        {**base, "specimen": "S1", "roi": "b", "item": "b", "fast": [0.20] * 3, "final": [0.27] * 3, "D_pp": 6.0,
         "reference": 0.27},  # bad (7 pp low), caught by the rescan, fixed by the slow scan
        {**base, "specimen": "S2", "roi": "c", "item": "c", "fast": [0.40, 0.45, 0.40], "final": [0.41] * 3,
         "D_pp": None, "reference": 0.41},  # range 5 pp: slow scan by step 1
        {**base, "specimen": "S2", "roi": "d", "item": "d", "fast": [0.50] * 3, "final": [0.53] * 3, "D_pp": 3.0,
         "reference": 0.50},  # good, flagged anyway: a false alarm
    ]


def test_apply_and_metrics():
    rows = r.apply_e18(items_fixture())
    assert [x["decision"] for x in rows] == ["accept_fast_after_rescan", "after_rescan_accept_slow", "accept_slow",
                                             "after_rescan_accept_slow"]
    assert [x["cost_charged"] for x in rows] == [3.0, 33.0, 31.0, 33.0]
    m = r.e18_metrics(rows)
    assert (m["rescans"], m["flagged"], m["bad_rows"], m["bad_reaching_rescan"], m["bad_caught_by_rescan"],
            m["false_alarms"], m["wrong_accepts"], m["slow_scans"]) == (3, 2, 1, 1, 1, 1, 0, 3)
    assert m["raw_beam"] == pytest.approx(100.0 / 4)
    # starter weighting: S1 errors 0 and 0, S2 errors 0 and 3 -> (0 + 1.5) / 2
    assert m["mae_all_pp"] == pytest.approx(0.75)
    e = r.e12.metrics(r.apply_e12(items_fixture()), "specimen")
    assert (e["wrong_accepts"], e["slow_scans"]) == (1, 1)  # E12 accepts the bad field at the fast scan


def test_random_control():
    its = items_fixture()
    rc = r.random_control(its, {"S1": 1, "S2": 0})
    assert rc["n_assignments"] == 2 and rc["exhaustive"]
    assert rc["slow_scans_mean"] == 1.0
    assert rc["wrong_accepts_min"] == 0 and rc["wrong_accepts_max"] == 1 and rc["wrong_accepts_mean"] == 0.5
    none = r.random_control(its, {})
    fast = r.e12.metrics(r.always(its, False), "specimen")
    assert none["mae_all_pp_mean"] == pytest.approx(fast["mae_all_pp"]) and none["n_assignments"] == 1
    sampled = r.random_control(its, {"S1": 1, "S2": 1}, max_draws=3)
    assert sampled["n_assignments"] == 3 and not sampled["exhaustive"]


def test_choice_rules():
    cost = {"a": 100, "b": 200, "c": 200, "d": 50}
    assert r.choose_config({"a": 1.2, "b": 0.5, "c": 0.4, "d": 1.3}, cost) == ("a", True)
    assert r.choose_config({"a": 1.3, "b": 0.5, "c": 0.4, "d": 1.3}, cost) == ("c", True)  # equal cost: smaller
    assert r.choose_config({"a": 1.3, "b": 1.6, "c": 1.4, "d": 2.0}, cost) == ("a", False)
    assert r.choose_config({"x": 1.25}, {"x": 1}) == ("x", True)  # inclusive
    assert r.choose_final_mode(2.0, 1.85) == "fused"
    assert r.choose_final_mode(2.0, 1.79) == "slow_only"
    assert r.rms([3.0, -4.0, None]) == pytest.approx(math.sqrt(12.5))


# ---------------------------------------------------------------- guards


def test_pilot_path_guard():
    assert r.guard_pilot_path(r.CACHE / "inner_AsCast" / "seed0" / "x.npy")
    assert r.guard_pilot_path(r.RUNS / "inner_AsCast" / "seed0" / "final.pt")
    for bad in (r.CACHE / "outer_AsCast" / "seed0" / "x.npy", r.ROOT / "runs_e16" / "inner_AsCast" / "final.pt",
                r.RUNS / "outer_AsCast" / "seed0" / "final.pt", r.ROOT / "cache/other_sem/x.npy"):
        with pytest.raises(SystemExit):
            r.guard_pilot_path(bad)


def test_checkpoint_guard():
    ck = {"fold": "outer_S", "seed": 1, "config": {"training_rois": ["t1", "t2"]}, "settings": {}}
    r.guard_checkpoint(ck, "outer_S", 1, ["p1"])
    with pytest.raises(SystemExit):
        r.guard_checkpoint(ck, "outer_S", 2, ["p1"])
    with pytest.raises(SystemExit):
        r.guard_checkpoint(ck, "outer_S", 1, ["t2"])
    with pytest.raises(SystemExit):
        r.guard_checkpoint(ck, "outer_S", 1, ["p1"], "e16")  # an E16 model must record its shells
    r.guard_checkpoint({**ck, "settings": {"e16_shells": {}}}, "outer_S", 1, ["p1"], "e16")


def test_main_stage_refuses_without_the_flag_and_without_a_fixed_design(monkeypatch):
    with pytest.raises(SystemExit):
        r.main(["--stage", "main"])
    pytest.importorskip("torch")
    monkeypatch.setattr(r, "CHOSEN_CONFIG", None)
    with pytest.raises(SystemExit, match="not fixed"):
        r.run_main("cpu")


# ---------------------------------------------------------------- main stage on fabricated data


def fabricated_fields():
    """Two folds, two fields each. Field 'shell' shows more light area on its slow scan than on its fast scan (a
    shared under-read that the slow scan reveals); field 'noisy' gets seed-dependent fast readings (range > tau)."""
    fields = {}
    for k, (fold, specimen) in enumerate((("outer_S1", "S1"), ("outer_S2", "S2"))):
        out = []
        for j, name in enumerate(("plain", "shell" if k == 0 else "noisy")):
            base = texture(seed=10 + 2 * k + j)
            fast = base[38:38 + 1024, 38:38 + 1024].copy()
            slow = fast.copy()
            if name == "shell":
                import cv2

                grown = cv2.dilate((slow > 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                slow[grown] = 200
            out.append({"roi": f"{specimen}_{name}", "specimen": specimen, "fold": fold, "fast_img": fast,
                        "slow_img": slow, "reference": float(np.mean(slow > 128)), "cost_fast": 0.3 * 1024 ** 2,
                        "cost_slow": 10.0 * 1024 ** 2, "dwell_slow": 1e-05})
        fields[fold] = out
    return fields


def test_main_rows_end_to_end_with_a_fake_model():
    fields = fabricated_fields()
    loaded = []

    noisy = r.normalise_whole(fields["outer_S2"][1]["fast_img"])

    def load_reader(fold, seed):
        loaded.append((fold, seed))

        def predict(x_norm):
            x = np.asarray(x_norm, np.float32)
            if x.shape == noisy.shape and np.array_equal(x, noisy):  # the noisy field: readings differ by seed
                x = x + 0.6 * seed
            return pointwise_predict(x)

        return predict

    rows = r.main_rows_for_set("fake", fields, load_reader, "4x192/pool-32", "slow_only")
    assert sorted(loaded) == [(f, s) for f in ("outer_S1", "outer_S2") for s in r.SEEDS]  # each model once
    by = {x["roi"]: x for x in rows}
    assert by["S1_plain"]["decision"] == "accept_fast_after_rescan"
    assert by["S1_plain"]["D_pp"] == pytest.approx(0.0, abs=1e-9)
    assert by["S1_shell"]["D_pp"] > r.MARGIN_PP and by["S1_shell"]["decision"] == "after_rescan_accept_slow"
    assert by["S1_shell"]["bad_fast"] and by["S1_shell"]["error_pp"] == pytest.approx(0.0, abs=1e-9)
    assert by["S2_noisy"]["fast_range_pp"] > r.TAU and not by["S2_noisy"]["rescanned"]
    assert by["S2_noisy"]["D_pp"] is None and by["S2_noisy"]["cost_windows"] == 0.0
    win = 10.0 * r.scanned_pixels(r.make_layout("4x192", 32))
    assert by["S1_plain"]["cost_charged"] == pytest.approx(0.3 * 1024 ** 2 + win)
    assert by["S1_shell"]["cost_charged"] == pytest.approx(0.3 * 1024 ** 2 + win + 10.0 * 1024 ** 2)
    lines = r.main_lines_from_rows("fake", rows)
    assert any(line.startswith("| E18 |") for line in lines) and any("S1_shell" in line for line in lines)
    assert any(line.startswith("| E12 as published (fused) |") for line in lines)
    again = r.apply_e18([{**it, "cost_windows": win} for it in r.items_from_rows(rows)])
    assert [x["decision"] for x in again] == [x["decision"] for x in rows]
