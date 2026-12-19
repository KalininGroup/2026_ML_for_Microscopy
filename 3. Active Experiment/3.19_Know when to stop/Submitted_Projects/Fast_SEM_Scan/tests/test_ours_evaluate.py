"""CPU checks of ours.evaluate (E1, E2, E3) on the starter's synthetic demo with a fabricated
cache: numbers against an independent hand computation, the starter's two-level aggregation,
cache checks, the preregistration guard, several seeds, baseline rows, that no image file
is opened, (E2) fusion modes, both cost conventions and the H2 numbers, and (E3) the
calibration tables, an independent re-derivation of the risk-model selection, held-out
predictions, summary, H4 numbers, table and figures, the access guard, the order of work,
and that held-out labels and the held-out specimen's inner predictions change nothing in
that fold's fit."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage, stats

from reliable_sem.benchmark import run as starter_run
from reliable_sem.core import Dataset, ThresholdModel
from reliable_sem.demo import make_demo

pytest.importorskip("cv2")  # OpenCV is not in pyproject's dependencies; ours.fuse needs it
from ours import evaluate  # noqa: E402
from ours import reliability as rel  # noqa: E402
from ours.common import REPO_ROOT, VIEWS, LeakageError, cache_dir, index_sha256, resolve_fold  # noqa: E402

SIDE = 128
EXTRA = SIDE * SIDE // 16  # se_high map: label plus EXTRA false carbide pixels = +6.25 pp exactly
H6_NAMES = {"synthetic_0": "AsCast", "synthetic_1": "Q980_0h_WC", "synthetic_2": "Q980_9h_AC"}


def build_demo(path, drop=(), rename=None):
    make_demo(path, side=SIDE)
    index = path / "index.json"
    doc = json.loads(index.read_text())
    doc["regions"] = [r for r in doc["regions"] if r["roi"] not in drop]
    for r in doc["regions"]:
        r["specimen"] = (rename or {}).get(r["specimen"], r["specimen"])
    index.write_text(json.dumps(doc, indent=2))
    return path


def fabricate_cache(data, root, seed):
    """Maps in the layout of ours.predict. bse_low: smoothed label + noise (depends on seed);
    bse_high: the label (error 0, IoU 1); se_low: the label shifted 3 px (error 0, IoU < 1);
    se_high: the label plus EXTRA false carbide pixels (+6.25 pp)."""

    def e1_maps(region, lab, rng):
        maps = {
            "bse_low": np.clip(ndimage.gaussian_filter(lab.astype(float), 1.5)
                               + rng.normal(0, 0.15 + 0.05 * seed, lab.shape), 0, 1),
            "bse_high": np.where(lab, 0.9, 0.1),
            "se_low": np.roll(np.where(lab, 0.8, 0.2), 3, axis=1),
            "se_high": np.where(lab, 0.9, 0.1),
        }
        maps["se_high"].flat[np.flatnonzero(~lab)[:EXTRA]] = 0.9
        return maps

    write_cache(data, root, seed, e1_maps)


def write_cache(data, root, seed, make_maps):
    """make_maps(region, label, rng) -> {view: map}; written as float16 with meta.json."""
    ds = Dataset(data)
    for held_out, train, test in ds.folds():
        fold = f"outer_{held_out}"
        d = cache_dir(root, fold, seed)
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng([seed, sum(map(ord, held_out))])
        entries = {}
        for r in test:
            maps = make_maps(r, ds.label(r["roi"]), rng)
            for view, p in maps.items():
                p16 = p.astype(np.float16)
                np.save(d / f"{r['roi']}__{view}.npy", p16)
                entries[f"{r['roi']}__{view}"] = {
                    "roi": r["roi"], "view": view,
                    "fraction_p50": float((p16.astype(np.float32) > 0.5).mean()),
                }
        meta = {"fold": fold, "seed": seed, "checkpoint": "synthetic", "checkpoint_sha256": "0" * 64,
                "created": {"local": "n/a", "utc": "n/a"}, "data_index_sha256": index_sha256(data),
                "predict_rois": [r["roi"] for r in test], "training_rois": [r["roi"] for r in train],
                "entries": entries}
        (d / "meta.json").write_text(json.dumps(meta))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("e1")
    data = build_demo(root / "demo")
    for seed in (0, 1, 2):
        fabricate_cache(data, root / "cache", seed)
    prereg = root / "prereg.md"
    prereg.write_text("stand-in for PREREGISTRATION.md\n")
    return {"root": root, "data": data, "cache": root / "cache", "prereg": prereg}


def e1(world, out, *extra, seeds=("0",), cache=None, data=None):
    return evaluate.main(["e1", "--data", str(data or world["data"]),
                          "--cache-root", str(cache or world["cache"]), "--seeds", *seeds,
                          "--out", str(out), "--prereg", str(world["prereg"]), *extra])


def read_rows(out):
    with (out / "roi_results.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_summary(out):
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


def two_level(rows, key):
    specimens = sorted({r["specimen"] for r in rows})
    return np.mean([np.mean([float(r[key]) for r in rows if r["specimen"] == s]) for s in specimens])


# ------------------------------------------------------------------ numbers


def test_threshold_is_strict_and_from_settings():
    half = np.float16(0.5)
    p = np.array([half, np.nextafter(half, np.float16(1)), np.nextafter(half, np.float16(0))])
    assert evaluate.SETTINGS["threshold"] == 0.5
    assert evaluate.carbide_mask(p).tolist() == [False, True, False]


def test_rows_match_hand_computation(world, tmp_path, capsys):
    out = tmp_path / "out"
    assert e1(world, out) == 0
    assert "kill check" in capsys.readouterr().out
    rows = read_rows(out)
    regions = {r["roi"]: r for r in json.loads((world["data"] / "index.json").read_text())["regions"]}
    assert len(rows) == 48 and len({(r["roi"], r["view"]) for r in rows}) == 48
    for row in rows:
        roi, view = row["roi"], row["view"]
        assert row["fold"] == f"outer_{row['specimen']}" and row["policy"] == f"unet_{view}"
        lab = np.load(world["data"] / "labels" / f"{roi}.npy").astype(bool)
        p = np.load(world["cache"] / row["fold"] / "seed0" / f"{roi}__{view}.npy")
        m = p.astype(np.float64) > 0.5
        pred, ref = m.sum() / m.size, lab.sum() / lab.size
        dwell = regions[roi]["views"]
        cost = dwell[view]["dwell_s"] * 1e6 * SIDE * SIDE
        low = dwell["bse_low"]["dwell_s"] * 1e6 * SIDE * SIDE
        expected = {
            "predicted_fraction": pred, "reference_fraction": ref,
            "error_pp": 100 * abs(pred - ref), "signed_error_pp": 100 * (pred - ref),
            "iou": (m & lab).sum() / (m | lab).sum(),
            "cost_single_view": cost, "cost_with_bse_low": cost if view == "bse_low" else cost + low,
        }
        for key, value in expected.items():
            assert float(row[key]) == pytest.approx(value, rel=1e-12, abs=1e-12), (roi, view, key)
        assert row["replay_requests"] == ("bse_low" if view == "bse_low" else f"bse_low;{view}")
        if view == "se_high":  # known shift
            assert float(row["signed_error_pp"]) == pytest.approx(6.25, abs=1e-9)
        if view == "bse_high":
            assert float(row["error_pp"]) == 0 and float(row["iou"]) == 1
        if view == "se_low":
            assert float(row["error_pp"]) == pytest.approx(0, abs=1e-9) and float(row["iou"]) < 1
    summary = read_summary(out)
    assert summary["per_seed"]["0"]["unet_se_high"]["regions_within_5pp"] == 0
    assert summary["per_seed"]["0"]["unet_bse_high"]["regions_within_2pp"] == 12
    assert summary["verdict"]["h6_predicted_order_holds"] is None  # synthetic names


def test_summary_is_two_level_mean_with_unequal_regions(world, tmp_path):
    """One specimen has 3 regions, so the two-level mean differs from the plain mean."""
    data = build_demo(tmp_path / "demo", drop=("synthetic_0_3",), rename=H6_NAMES)
    fabricate_cache(data, tmp_path / "cache", 0)
    out = tmp_path / "out"
    e1(world, out, cache=tmp_path / "cache", data=data)
    rows, summary = read_rows(out), read_summary(out)
    assert summary["n_regions"] == 11 and summary["specimens"] == list(evaluate.H6_ORDER)
    for view in VIEWS:
        g = [r for r in rows if r["view"] == view]
        v = summary["per_seed"]["0"][f"unet_{view}"]
        assert v["n_regions"] == 11 and v["coverage"] == 1.0
        for key, name in (("error_pp", "macro_mae_pp"), ("iou", "macro_iou"),
                          ("signed_error_pp", "mean_signed_error_pp")):
            assert v[name] == pytest.approx(two_level(g, key), abs=1e-12)
        assert v["regions_within_5pp"] == sum(float(r["error_pp"]) <= 5 for r in g)
        assert v["regions_within_2pp"] == sum(float(r["error_pp"]) <= 2 for r in g)
        assert v["max_region_error_pp"] == max(float(r["error_pp"]) for r in g)
        for s in v["per_specimen"]:
            e = [float(r["error_pp"]) for r in g if r["specimen"] == s["specimen"]]
            assert s["mae_pp"] == pytest.approx(np.mean(e), abs=1e-12) and s["n_rois"] == len(e)
    low = [r for r in rows if r["view"] == "bse_low"]
    assert abs(two_level(low, "error_pp") - np.mean([float(r["error_pp"]) for r in low])) > 1e-6
    v = summary["verdict"]
    by_specimen = {s["specimen"]: s["mae_pp"] for s in summary["per_seed"]["0"]["unet_bse_low"]["per_specimen"]}
    assert v["h6_order"] == list(evaluate.H6_ORDER)
    assert v["h6_specimen_mae_pp"] == [by_specimen[s] for s in evaluate.H6_ORDER]
    a, b, c = v["h6_specimen_mae_pp"]
    assert v["h6_predicted_order_holds"] == (a > b > c)
    assert v["kill_check"] == ("PASS" if v["macro_mae_pp"] < 14.26 else "FAIL")
    assert [r["specimen"] for r in v["bse_low_regions"]] == ["AsCast"] * 3 + ["Q980_0h_WC"] * 4 + ["Q980_9h_AC"] * 4


def test_several_seeds_mean_and_range(world, tmp_path):
    out = tmp_path / "out"
    e1(world, out, seeds=("0", "1", "2"))
    rows, summary = read_rows(out), read_summary(out)
    assert summary["seeds_evaluated"] == [0, 1, 2] and len(rows) == 3 * 48
    for view in VIEWS:
        maes = [two_level([r for r in rows if r["seed"] == str(s) and r["view"] == view], "error_pp")
                for s in (0, 1, 2)]
        o = summary["over_seeds"][f"unet_{view}"]
        assert o["macro_mae_pp"] == pytest.approx(maes, abs=1e-12)
        assert o["mean"] == pytest.approx(np.mean(maes), abs=1e-12)
        assert o["min"] == pytest.approx(min(maes), abs=1e-12) and o["max"] == pytest.approx(max(maes), abs=1e-12)
    assert summary["over_seeds"]["unet_bse_low"]["range"] > 0.01
    assert summary["over_seeds"]["unet_bse_high"]["range"] == 0
    assert summary["over_seeds"]["unet_se_high"]["mean"] == pytest.approx(6.25, abs=1e-9)
    assert "over seeds [0, 1, 2]" in (out / "table1.md").read_text()


# ------------------------------------------------------------- refusals


def test_missing_files_are_listed(world, tmp_path):
    cache = tmp_path / "cache"
    shutil.copytree(world["cache"], cache)
    gone = cache / "outer_synthetic_1" / "seed0" / "synthetic_1_2__se_low.npy"
    gone.unlink()
    (cache / "outer_synthetic_2" / "seed0" / "meta.json").unlink()
    with pytest.raises(SystemExit) as err:
        e1(world, tmp_path / "out", cache=cache)
    msg = str(err.value)
    assert "2 of 51" in msg and "synthetic_1_2__se_low.npy" in msg and "meta.json" in msg
    assert not (tmp_path / "out").exists()


def test_whole_seed_absent(world, tmp_path):
    with pytest.raises(SystemExit, match="seed 7: all 51 cache files absent"):
        e1(world, tmp_path / "a", seeds=("0", "7"))
    out = tmp_path / "b"
    e1(world, out, "--allow-missing-seeds", seeds=("0", "7"))
    s = read_summary(out)
    assert s["seeds_evaluated"] == [0] and s["seeds_skipped_all_files_absent"] == [7] and s["over_seeds"] == {}
    with pytest.raises(SystemExit, match="no requested seed"):
        e1(world, tmp_path / "c", "--allow-missing-seeds", seeds=("7",))
    cache = tmp_path / "cache"
    shutil.copytree(world["cache"], cache)
    (cache / "outer_synthetic_0" / "seed1" / "synthetic_0_0__bse_low.npy").unlink()
    with pytest.raises(SystemExit, match="seed 1: 1 of 51"):  # a partial seed is never skipped
        e1(world, tmp_path / "d", "--allow-missing-seeds", seeds=("0", "1"), cache=cache)


def test_refuses_without_preregistration(world, tmp_path):
    assert evaluate.PREREG_PATH == REPO_ROOT / "PREREGISTRATION.md"
    assert evaluate.parse_args(["e1"]).prereg == str(evaluate.PREREG_PATH)
    missing = tmp_path / "PREREGISTRATION.md"
    with pytest.raises(SystemExit, match="refusing to evaluate"):
        evaluate.main(["e1", "--data", str(world["data"]), "--cache-root", str(world["cache"]),
                       "--out", str(tmp_path / "out"), "--prereg", str(missing)])
    assert not (tmp_path / "out").exists()
    out = tmp_path / "ok"
    e1(world, out)
    s = read_summary(out)
    assert s["preregistration"]["sha256"] == hashlib.sha256(world["prereg"].read_bytes()).hexdigest()
    assert s["run_time"]["local"] and s["run_time"]["utc"].endswith("+00:00")
    assert s["preregistration"]["sha256"] in (out / "table1.md").read_text()


@pytest.mark.parametrize("corruption", ["seed", "leak", "index", "stale", "dtype"])
def test_cache_metadata_is_checked(world, tmp_path, corruption):
    cache = tmp_path / "cache"
    shutil.copytree(world["cache"], cache)
    d = cache / "outer_synthetic_1" / "seed0"
    meta = json.loads((d / "meta.json").read_text())
    if corruption == "seed":
        meta["seed"] = 5
    elif corruption == "leak":
        meta["training_rois"].append(meta["predict_rois"][0])
    elif corruption == "index":
        meta["data_index_sha256"] = "f" * 64
    elif corruption == "stale":
        meta["entries"]["synthetic_1_0__bse_low"]["fraction_p50"] += 0.01
    else:
        f = d / "synthetic_1_0__bse_low.npy"
        np.save(f, np.load(f).astype(np.float32))
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        e1(world, tmp_path / "out", cache=cache)


def test_never_opens_an_image(world, tmp_path, monkeypatch):
    real_load = np.load

    def no_images(*a, **k):
        raise AssertionError("evaluate opened an image")

    def guarded_load(file, *a, **k):
        if "images" in Path(file).parts:
            raise AssertionError(f"evaluate opened {file}")
        return real_load(file, *a, **k)

    monkeypatch.setattr(Dataset, "image", no_images)
    monkeypatch.setattr(np, "load", guarded_load)
    out = tmp_path / "out"
    assert e1(world, out) == 0
    monkeypatch.undo()
    assert len(read_rows(out)) == 48


# ------------------------------------------------------------ baselines


def test_baseline_rows_in_table(world, tmp_path):
    fitted, otsu = tmp_path / "fitted", tmp_path / "otsu"
    starter_run(world["data"], fitted, "fitted")
    starter_run(world["data"], otsu, "otsu")
    out = tmp_path / "out"
    e1(world, out, "--baseline-dirs", str(fitted), str(otsu))
    table = (out / "table1.md").read_text()
    names = [line.split(" | ")[0][2:] for line in table.splitlines()
             if line.startswith("| starter") or line.startswith("| unet")]
    assert names == ([f"starter fitted: {c}" for c in evaluate.CONTROLS]
                     + [f"starter otsu: {c}" for c in evaluate.CONTROLS]
                     + [f"unet_{v} (seed 0)" for v in VIEWS])
    for directory, method in ((fitted, "fitted"), (otsu, "otsu")):
        doc = json.loads((directory / "summary.json").read_text())
        for c in evaluate.CONTROLS:
            line = next(x for x in table.splitlines() if x.startswith(f"| starter {method}: {c} |"))
            assert line.split(" | ")[1] == f"{doc['policies'][c]['mae_pp']:.2f}"
    s = read_summary(out)
    assert all(c["reproduces_expected"] is None for b in s["baselines"] for c in b["controls"].values())
    assert "does not reproduce" not in table
    doc = json.loads((fitted / "summary.json").read_text())
    doc["synthetic_demo"] = False
    (tmp_path / "real_like").mkdir()
    (tmp_path / "real_like" / "summary.json").write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="refusing to mix"):
        e1(world, tmp_path / "out2", "--baseline-dirs", str(tmp_path / "real_like"))


# ------------------------------------------------------------------- E2

# Designed shift of each view onto bse_low, per region in index order: the view's pixel (y, x)
# shows the reference pixel (y + dy, x + dx). None = an unrelated map (NCC peak far below 0.3).
# synthetic_1_3's se_high is shifted by exactly 32 px: found on the window edge, so rejected.
SE_LOW_SHIFTS = [(0, 0), None, (-5, 4), (7, 7), (-9, -1), (2, 10), (0, -6), (-3, 3),
                 (6, -8), (1, 1), (-7, 0), (4, 5)]
BSE_HIGH_SHIFTS = [(1, -1), (0, 0), (-2, 6), (5, -5), (3, 3), (-10, 2), (8, 0), (0, 9),
                   (-4, -4), (2, -7), (6, 1), (-1, -3)]
SE_HIGH_SHIFTS = [(2, 2), (-3, 0), (0, 5), (4, -6), (-6, 4), (1, -2), (9, 3), (32, 0),
                  None, (5, 0), (0, -1), (3, -9)]
N_PIXEL = {2: 11, 3: 12, 4: 11, 5: 9}  # regions fused pixel-wise per view set, by design


def displaced(content, shift, fill):
    """added[y, x] = content[y + dy, x + dx], fill where that falls outside the map."""
    dy, dx = shift
    h, w = content.shape
    yy, xx = np.mgrid[:h, :w]
    sy, sx = yy + dy, xx + dx
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    return np.where(valid, content[np.clip(sy, 0, h - 1), np.clip(sx, 0, w - 1)], fill)


def on_reference_grid(added, shift):
    """Inverse of displaced, by index arrays: aligned map (0 where uncovered) and coverage."""
    dy, dx = shift
    h, w = added.shape
    yy, xx = np.mgrid[:h, :w]
    sy, sx = yy - dy, xx - dx
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    return np.where(valid, added[np.clip(sy, 0, h - 1), np.clip(sx, 0, w - 1)], 0.0), valid


def design(data):
    rois = [r["roi"] for r in Dataset(data).regions]
    return {roi: {"se_low": SE_LOW_SHIFTS[i], "bse_high": BSE_HIGH_SHIFTS[i], "se_high": SE_HIGH_SHIFTS[i]}
            for i, roi in enumerate(rois)}


def fabricate_e2_cache(data, root, seed):
    """bse_low: smoothed label + noise (depends on seed); the other views: label maps of
    different contrast moved by the designed shifts (edge strips filled), or unrelated noise."""
    shifts = design(data)
    contents = {"se_low": (0.75, 0.2, 0.95), "bse_high": (0.9, 0.1, 0.05), "se_high": (0.85, 0.15, 0.15)}

    def e2_maps(region, lab, rng):
        maps = {"bse_low": np.clip(ndimage.gaussian_filter(lab.astype(float), 1.5)
                                   + rng.normal(0, 0.15 + 0.05 * seed, lab.shape), 0, 1)}
        for view, (hi, lo, fill) in contents.items():
            shift = shifts[region["roi"]][view]
            maps[view] = (rng.uniform(0, 1, lab.shape) if shift is None
                          else displaced(np.where(lab, hi, lo), shift, fill))
        return maps

    write_cache(data, root, seed, e2_maps)


def passes(shift):
    return shift is not None and max(abs(shift[0]), abs(shift[1])) < 32


def expected_e2(data, cache, seed):
    """Every E2 region value computed independently: designed shifts instead of estimated
    ones, index-array alignment, dwell * 1e6 * pixels for cost."""
    ds = Dataset(data)
    shifts = design(data)
    out = {}
    for held_out, _, test in ds.folds():
        d = cache / f"outer_{held_out}" / f"seed{seed}"
        for r in test:
            roi, lab = r["roi"], ds.label(r["roi"])
            ref = lab.sum() / lab.size
            maps = {v: np.load(d / f"{roi}__{v}.npy").astype(np.float64) for v in VIEWS}
            frac = {v: (maps[v] > 0.5).sum() / lab.size for v in VIEWS}
            cost = {v: r["views"][v]["dwell_s"] * 1e6 * SIDE * SIDE for v in VIEWS}
            for k, views in enumerate(evaluate.VIEW_SETS, 1):
                fused = None
                if len(views) == 1:
                    mode, fused = "single", maps["bse_low"]
                elif all(passes(shifts[roi][v]) for v in views[1:]):
                    total, count = maps["bse_low"].copy(), np.ones(lab.shape)
                    for v in views[1:]:
                        aligned, valid = on_reference_grid(maps[v], shifts[roi][v])
                        total, count = total + aligned, count + valid
                    mode, fused = "pixel", total / count
                else:
                    mode = "fraction_mean"
                fmean = sum(frac[v] for v in views) / len(views)
                pred = fmean if fused is None else (fused > 0.5).sum() / lab.size
                m = None if fused is None else fused > 0.5
                charged = sum(cost[v] for v in views)
                free = charged - sum(cost[v] for v in views if v.startswith("se_")
                                     and v.replace("se_", "bse_") in views)
                out[(roi, k)] = {
                    "specimen": r["specimen"], "mode": mode,
                    "predicted_fraction": pred, "reference_fraction": ref,
                    "error_pp": 100 * abs(pred - ref), "signed_error_pp": 100 * (pred - ref),
                    "iou": None if m is None else (m & lab).sum() / (m | lab).sum(),
                    "diagnostic_fraction_mean": fmean, "diagnostic_error_pp": 100 * abs(fmean - ref),
                    "cost_charged": charged, "cost_se_free": free,
                    "cost_charged_low_units": charged / cost["bse_low"],
                    "cost_se_free_low_units": free / cost["bse_low"],
                    **{f"fraction_{v}": frac[v] for v in views},
                }
    return out


def two_level_dicts(values: dict, k: int, key: str):
    """Two-level mean over the regions of view set k that have a value for key."""
    pts = [(e["specimen"], e[key]) for (roi, kk), e in values.items() if kk == k and e[key] is not None]
    specimens = sorted({s for s, _ in pts})
    return np.mean([np.mean([x for s2, x in pts if s2 == s]) for s in specimens])


@pytest.fixture(scope="module")
def e2world(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2")
    data = build_demo(root / "demo")
    for seed in (0, 1, 2):
        fabricate_e2_cache(data, root / "cache", seed)
    prereg = root / "prereg.md"
    prereg.write_text("stand-in for PREREGISTRATION.md\n")
    out = root / "out"
    assert e2(prereg, data, root / "cache", out, seeds=("0", "1", "2")) == 0
    return {"root": root, "data": data, "cache": root / "cache", "prereg": prereg, "out": out}


def e2(prereg, data, cache, out, *extra, seeds=("0",)):
    return evaluate.main(["e2", "--data", str(data), "--cache-root", str(cache), "--seeds", *seeds,
                          "--out", str(out), "--prereg", str(prereg), *extra])


def test_e2_rows_match_hand_computation(e2world):
    rows = read_rows(e2world["out"])
    shifts = design(e2world["data"])
    assert len(rows) == 3 * 12 * 5
    for seed in (0, 1, 2):
        expected = expected_e2(e2world["data"], e2world["cache"], seed)
        for row in (r for r in rows if r["seed"] == str(seed)):
            k = int(row["view_set_index"])
            views = evaluate.VIEW_SETS[k - 1]
            e = expected[(row["roi"], k)]
            assert row["view_set"] == "+".join(views) and row["mode"] == e["mode"], (row["roi"], k)
            for key, value in e.items():
                if key in ("specimen", "mode"):
                    continue
                if value is None:
                    assert row[key] == "", (row["roi"], k, key)
                else:
                    assert float(row[key]) == pytest.approx(value, rel=1e-12, abs=1e-12), (row["roi"], k, key)
            for v in evaluate.ADDED_VIEWS:
                if v not in views:
                    assert row[f"{v}_dy"] == row[f"{v}_ok"] == "" and f"fraction_{v}" not in e
                    continue
                s = shifts[row["roi"]][v]
                assert row[f"{v}_ok"] == str(passes(s)), (row["roi"], v)
                if s is not None:  # found, including the one on the window edge
                    assert (int(row[f"{v}_dy"]), int(row[f"{v}_dx"])) == s
                    assert float(row[f"{v}_peak"]) > 0.5
                else:
                    assert float(row[f"{v}_peak"]) < 0.3 and "peak" in row[f"{v}_reason"]
            if row["roi"] == "synthetic_1_3" and "se_high" in views:
                assert "edge" in row["se_high_reason"]


def test_e2_summary_costs_and_h2_match_hand_computation(e2world):
    s = read_summary(e2world["out"])
    assert s["experiment"] == "E2" and s["seeds_evaluated"] == [0, 1, 2]
    assert s["view_sets"] == [list(v) for v in evaluate.VIEW_SETS]
    names = ["+".join(v) for v in evaluate.VIEW_SETS]
    # demo dwell: bse_low/se_low 5e-7 (even regions) or 3e-7 (odd), bse_high/se_high 1e-5,
    # so a high view costs 20 or 100/3 low views: 80/3 on average in every specimen
    units = {1: (1, 1), 2: (2, 1), 3: (83 / 3, 83 / 3), 4: (86 / 3, 83 / 3), 5: (166 / 3, 83 / 3)}
    mae = {}
    for seed in (0, 1, 2):
        expected = expected_e2(e2world["data"], e2world["cache"], seed)
        for k, name in enumerate(names, 1):
            v = s["per_seed"][str(seed)][name]
            recs = [e for (roi, kk), e in expected.items() if kk == k]
            assert v["macro_mae_pp"] == pytest.approx(two_level_dicts(expected, k, "error_pp"), abs=1e-12)
            mae[seed, k] = v["macro_mae_pp"]
            for spec in s["specimens"]:
                errs = [e["error_pp"] for e in recs if e["specimen"] == spec]
                assert v["per_specimen_mae_pp"][spec] == pytest.approx(np.mean(errs), abs=1e-12)
            assert v["mean_signed_error_pp"] == pytest.approx(two_level_dicts(expected, k, "signed_error_pp"), abs=1e-12)
            assert v["regions_within_5pp"] == sum(e["error_pp"] <= 5 for e in recs)
            assert v["regions_within_2pp"] == sum(e["error_pp"] <= 2 for e in recs)
            assert v["max_region_error_pp"] == pytest.approx(max(e["error_pp"] for e in recs), abs=1e-12)
            assert v["n_pixel"] == N_PIXEL.get(k, 0) == sum(e["mode"] == "pixel" for e in recs)
            assert v["n_single"] == (12 if k == 1 else 0)
            assert v["n_fraction_mean"] == 12 - v["n_pixel"] - v["n_single"]
            assert v["n_regions_with_fused_map"] == sum(e["iou"] is not None for e in recs)
            assert v["macro_iou"] == pytest.approx(two_level_dicts(expected, k, "iou"), abs=1e-12)
            for key in ("cost_charged", "cost_se_free", "cost_charged_low_units", "cost_se_free_low_units"):
                assert v[key] == pytest.approx(two_level_dicts(expected, k, key), rel=1e-12)
            assert (v["cost_charged_low_units"], v["cost_se_free_low_units"]) == pytest.approx(units[k], rel=1e-12)
            d = v["diagnostic_fraction_mean"]
            assert d["macro_mae_pp"] == pytest.approx(two_level_dicts(expected, k, "diagnostic_error_pp"), abs=1e-12)
            assert "not the preregistered" in d["note"]
        # the diagnostic differs from the preregistered estimate where pixel fusion happened
        assert s["per_seed"][str(seed)][names[1]]["diagnostic_fraction_mean"]["macro_mae_pp"] != mae[seed, 2]
    for k, name in enumerate(names, 1):
        o = s["over_seeds"][name]
        vals = [mae[seed, k] for seed in (0, 1, 2)]
        assert o["macro_mae_pp"] == vals and o["mean"] == pytest.approx(np.mean(vals), abs=1e-12)
        assert (o["min"], o["max"]) == (min(vals), max(vals))
    h2 = s["h2"]
    for seed in (0, 1, 2):
        h = h2["per_seed"][str(seed)]
        assert h["gain_se_low_pp"] == pytest.approx(mae[seed, 1] - mae[seed, 2], abs=1e-12)
        assert h["gain_bse_high_pp"] == pytest.approx(mae[seed, 1] - mae[seed, 3], abs=1e-12)
        assert h["extra_cost_se_low_low_units"] == pytest.approx({"charged": 1.0, "se_free": 0.0}, abs=1e-12)
        assert h["extra_cost_bse_high_low_units"] == pytest.approx({"charged": 80 / 3, "se_free": 80 / 3}, rel=1e-12)
        assert h["gain_per_extra_low_unit_charged_se_low"] == pytest.approx(h["gain_se_low_pp"] / 1.0, abs=1e-12)
        assert h["gain_per_extra_low_unit_charged_bse_high"] == pytest.approx(h["gain_bse_high_pp"] * 3 / 80, abs=1e-12)
    set1 = [mae[seed, 1] for seed in (0, 1, 2)]
    assert h2["set1_macro_mae_range_over_seeds_pp"] == pytest.approx(max(set1) - min(set1), abs=1e-12)
    assert "verdict" not in json.dumps(h2).replace("no pass/fail verdict", "")


def test_e2_table2(e2world):
    table = (e2world["out"] / "table2.md").read_text(encoding="utf-8")
    s = read_summary(e2world["out"])
    expected = expected_e2(e2world["data"], e2world["cache"], 0)
    assert table.startswith("# Table 2 (E2)") and "SYNTHETIC DATA" in table
    rows = [line.split(" | ") for line in table.splitlines() if line[:4] in {f"| {k}." for k in range(1, 6)}]
    main, diag = rows[:5], rows[5:]
    assert len(main) == 5 and len(diag) == 5
    cost_cells = {1: ("1.00 (6,554)", "1.00 (6,554)"), 2: ("2.00 (13,107)", "1.00 (6,554)"),
                  3: ("27.67 (170,394)", "27.67 (170,394)"), 4: ("28.67 (176,947)", "27.67 (170,394)"),
                  5: ("55.33 (340,787)", "27.67 (170,394)")}
    for k, cells in enumerate(main, 1):
        assert cells[0] == f"| {k}. " + "+".join(evaluate.VIEW_SETS[k - 1])
        assert cells[1] == f"{two_level_dicts(expected, k, 'error_pp'):.2f}"
        for i, spec in enumerate(s["specimens"]):
            errs = [e["error_pp"] for (roi, kk), e in expected.items() if kk == k and e["specimen"] == spec]
            assert cells[2 + i] == f"{np.mean(errs):.2f}"
        assert cells[5] == f"{two_level_dicts(expected, k, 'signed_error_pp'):+.2f}"
        assert cells[7] == ("n/a (one view)" if k == 1 else f"{N_PIXEL[k]}/12")
        n_map = 12 if k == 1 else N_PIXEL[k]
        assert cells[8] == f"{two_level_dicts(expected, k, 'iou'):.3f} ({n_map}/12)"
        assert (cells[9], cells[10].rstrip(" |")) == cost_cells[k]
    for k, cells in enumerate(diag, 1):
        assert cells[1].rstrip(" |") == f"{two_level_dicts(expected, k, 'diagnostic_error_pp'):.2f}"
    assert "Macro MAE (pp) over seeds [0, 1, 2], mean (min-max): 1. bse_low " in table
    for sentence in ("No signed-bias correction is applied.", evaluate.LABEL_SENTENCE, evaluate.IOU_SENTENCE,
                     "border pixels not covered by a shifted view use the mean of the views that do cover them",
                     "low-view units"):
        assert sentence in table
    assert evaluate.LABEL_SENTENCE == ("The masks were drawn using both SE and BSE contrast, so a gain from "
                                       "fusing them may partly reflect how the labels were made.")
    assert table.rstrip().splitlines()[-1].startswith(f"prereg.md sha256 {s['preregistration']['sha256']}; evaluated ")
    assert s["preregistration"]["sha256"] == hashlib.sha256(e2world["prereg"].read_bytes()).hexdigest()


def test_e2_set1_equals_e1_bse_low(e2world, tmp_path):
    out = tmp_path / "e1"
    evaluate.main(["e1", "--data", str(e2world["data"]), "--cache-root", str(e2world["cache"]),
                   "--seeds", "0", "1", "2", "--out", str(out), "--prereg", str(e2world["prereg"])])
    s1, s2 = read_summary(out), read_summary(e2world["out"])
    for seed in ("0", "1", "2"):
        a, b = s1["per_seed"][seed]["unet_bse_low"], s2["per_seed"][seed]["bse_low"]
        for key in ("macro_mae_pp", "macro_iou", "mean_signed_error_pp", "regions_within_5pp",
                    "regions_within_2pp", "max_region_error_pp"):
            assert a[key] == b[key], (seed, key)
        assert a["cost_single_view"] == b["cost_charged"]


def test_e2_one_seed_and_console(e2world, tmp_path, capsys):
    out = tmp_path / "out"
    assert e2(e2world["prereg"], e2world["data"], e2world["cache"], out, "--allow-missing-seeds",
              seeds=("0", "7")) == 0
    printed = capsys.readouterr().out
    assert "H2 numbers (no verdict)" in printed and "skipped seeds with no cache at all: [7]" in printed
    s = read_summary(out)
    assert s["seeds_evaluated"] == [0] and s["seeds_skipped_all_files_absent"] == [7]
    assert s["over_seeds"] == {} and s["h2"]["set1_macro_mae_range_over_seeds_pp"] is None
    assert "only seed 0 was evaluated" in (out / "table2.md").read_text(encoding="utf-8")
    assert len(read_rows(out)) == 60


def test_e2_refusals(e2world, tmp_path):
    w = e2world
    with pytest.raises(SystemExit, match="refusing to evaluate"):
        e2(tmp_path / "PREREGISTRATION.md", w["data"], w["cache"], tmp_path / "a")
    assert not (tmp_path / "a").exists()
    assert evaluate.parse_args(["e2"]).prereg == str(evaluate.PREREG_PATH)
    cache = tmp_path / "cache"
    shutil.copytree(w["cache"], cache)
    (cache / "outer_synthetic_2" / "seed1" / "synthetic_2_3__se_high.npy").unlink()
    with pytest.raises(SystemExit, match="seed 1: 1 of 51"):
        e2(w["prereg"], w["data"], cache, tmp_path / "b", "--allow-missing-seeds", seeds=("0", "1"))
    with pytest.raises(SystemExit, match="seed 7: all 51 cache files absent"):
        e2(w["prereg"], w["data"], w["cache"], tmp_path / "c", seeds=("0", "7"))
    assert not (tmp_path / "b").exists() and not (tmp_path / "c").exists()
    d = cache / "outer_synthetic_0" / "seed0"
    meta = json.loads((d / "meta.json").read_text())
    meta["entries"]["synthetic_0_2__se_low"]["fraction_p50"] += 0.01
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="map and meta.json disagree"):
        e2(w["prereg"], w["data"], cache, tmp_path / "d")
    meta["training_rois"].append(meta["predict_rois"][0])
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="trained on held-out"):
        e2(w["prereg"], w["data"], cache, tmp_path / "e")


def test_e2_never_opens_an_image(e2world, tmp_path, monkeypatch):
    real_load = np.load

    def guarded_load(file, *a, **k):
        if "images" in Path(file).parts:
            raise AssertionError(f"evaluate opened {file}")
        return real_load(file, *a, **k)

    monkeypatch.setattr(Dataset, "image", lambda *a, **k: (_ for _ in ()).throw(AssertionError("image")))
    monkeypatch.setattr(np, "load", guarded_load)
    assert e2(e2world["prereg"], e2world["data"], e2world["cache"], tmp_path / "out") == 0


def test_fuse_evaluate_reliability_do_not_import_torch():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import ours.fuse, ours.evaluate, ours.reliability; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))")
    done = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT / "src")],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


# ------------------------------------------------------------------- E3

E3_ADDED = ("se_low", "bse_high", "se_high")
E3_CONTENT = {"se_low": (0.8, 0.2), "bse_high": (0.85, 0.15), "se_high": (0.9, 0.1)}


def e3_design(fold, seed, i):
    """One region's maps in one cache (fold, seed; region i in index order): false-carbide share
    of bse_low (its pixels get 0.52-0.68, so uncertain and above 0.5), false-carbide share of each
    added view, the added views' shifts onto bse_low (None = unrelated noise, alignment fails)
    and the 8 TTA member offsets per view. Inner caches get 1.5x the false carbide."""
    rng = np.random.default_rng([sum(map(ord, fold)), seed, i])
    design = {
        "fp": (1.5 if fold.startswith("inner") else 1.0) * rng.uniform(0.01, 0.12),
        "added_fp": {v: rng.uniform(0, 0.04) for v in E3_ADDED},
        "shifts": {v: (int(rng.integers(-12, 13)), int(rng.integers(-12, 13))) for v in E3_ADDED},
        "members": {v: rng.uniform(-0.01, 0.01, 8) * (1 + i % 3) for v in VIEWS},
        "noise_seed": [sum(map(ord, fold)), seed, i, 1],
    }
    if (i + seed + len(fold)) % 5 == 0:
        design["shifts"]["se_low"] = None
    if (i + 2 * seed + len(fold)) % 7 == 0:
        design["shifts"]["bse_high"] = None
    return design


def e3_maps(fold, seed, i, lab):
    d = e3_design(fold, seed, i)
    rng = np.random.default_rng(d["noise_seed"])
    background = np.flatnonzero(~lab)
    low = np.where(lab, 0.9, 0.1) + rng.uniform(-0.05, 0.05, lab.shape)
    fp = rng.permutation(background)[:round(d["fp"] * lab.size)]
    low.flat[fp] = rng.uniform(0.52, 0.68, fp.size)
    maps = {"bse_low": low}
    for v in E3_ADDED:
        hi, lo = E3_CONTENT[v]
        content = np.where(lab, hi, lo)
        content.flat[rng.permutation(background)[:round(d["added_fp"][v] * lab.size)]] = hi
        shift = d["shifts"][v]
        maps[v] = rng.uniform(0, 1, lab.shape) if shift is None else displaced(content, shift, lo)
    return maps, d["members"]


def write_fold_cache(data, root, fold, seed, make_maps=e3_maps):
    """Cache of one outer or inner fold in the layout of ours.predict, meta.json with
    member_fraction_p50 and fraction_p40/50/60 as ours.predict writes them."""
    ds = Dataset(data)
    spec = resolve_fold(ds, fold)
    index = [r["roi"] for r in ds.regions]
    d = cache_dir(root, fold, seed)
    d.mkdir(parents=True, exist_ok=True)
    entries = {}
    for r in spec.predict_regions:
        maps, members = make_maps(fold, seed, index.index(r["roi"]), ds.label(r["roi"]))
        for view, p in maps.items():
            p16 = p.astype(np.float16)
            np.save(d / f"{r['roi']}__{view}.npy", p16)
            stored = p16.astype(np.float32)
            f50 = float((stored > 0.5).mean())
            entries[f"{r['roi']}__{view}"] = {
                "roi": r["roi"], "view": view, "shape": list(p16.shape),
                "member_fraction_p50": [float(x) for x in np.clip(f50 + members[view], 0, 1)],
                **{f"fraction_p{t}": float((stored > t / 100).mean()) for t in (40, 50, 60)},
            }
    meta = {"fold": fold, "seed": seed, "checkpoint": "synthetic", "checkpoint_sha256": "0" * 64,
            "created": {"local": "n/a", "utc": "n/a"}, "data_index_sha256": index_sha256(data),
            "predict_rois": spec.predict_rois, "training_rois": spec.train_rois, "entries": entries}
    (d / "meta.json").write_text(json.dumps(meta))


def fabricate_e3_cache(data, root, seeds=(0, 1, 2)):
    for specimen in sorted({r["specimen"] for r in Dataset(data).regions}):
        for seed in seeds:
            write_fold_cache(data, root, f"outer_{specimen}", seed)
        write_fold_cache(data, root, f"inner_{specimen}", 0)


def e3(prereg, data, cache, out, *extra, seeds=("0",)):
    return evaluate.main(["e3", "--data", str(data), "--cache-root", str(cache), "--seeds", *seeds,
                          "--inner-seed", "0", "--out", str(out), "--prereg", str(prereg), *extra])


NUMBERED = ("uncertain_share", "thr_sens", "boundary_len", "sdc", "tta_spread", "disagree_frac", "disagree_pixels")
STATES = (("bse_low",), ("bse_low", "se_low"), ("bse_low", "se_low", "bse_high"))
MODELS = ("chosen", "disagree_frac", "starter", "m0")


@pytest.fixture(scope="module")
def e3world(tmp_path_factory):
    root = tmp_path_factory.mktemp("e3")
    data = build_demo(root / "demo")
    fabricate_e3_cache(data, root / "cache")
    prereg = root / "prereg.md"
    prereg.write_text("stand-in for PREREGISTRATION.md\n")
    out = root / "out"
    assert e3(prereg, data, root / "cache", out, seeds=("0", "1", "2")) == 0
    return {"root": root, "data": data, "cache": root / "cache", "prereg": prereg, "out": out}


def read_csv(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def flag(x):
    return None if x == "" else x == "True"


def hand_map_features(p):
    y = p > 0.5
    n = p.size
    return {"uncertain_share": ((p > 0.3) & (p < 0.7)).sum() / n,
            "thr_sens": ((p > 0.4).sum() - (p > 0.6).sum()) / n,
            "boundary_len": (np.abs(np.diff(y.astype(int), axis=0)).sum()
                             + np.abs(np.diff(y.astype(int), axis=1)).sum()) / n,
            "sdc": 2 * (p * y).sum() / (p.sum() + y.sum())}


def hand_state(maps, shifts, entries, state):
    """Estimate, mode and features of one region at one state, independent of ours.fuse and
    ours.reliability: designed shifts, index-array alignment, plain numpy."""
    m = {v: np.asarray(maps[v], np.float64) for v in state}
    n = m["bse_low"].size
    frac = {v: (m[v] > 0.5).sum() / n for v in state}
    aligned = {"bse_low": (m["bse_low"], np.ones(m["bse_low"].shape, bool))}
    for v in state[1:]:
        aligned[v] = on_reference_grid(m[v], shifts[v]) if passes(shifts[v]) else (m[v], np.ones(m[v].shape, bool))
    if len(state) == 1:
        mode, fused = "single", m["bse_low"]
    elif all(passes(shifts[v]) for v in state[1:]):
        mode = "pixel"
        fused = sum(a for a, _ in aligned.values()) / sum(c.astype(float) for _, c in aligned.values())
    else:
        mode, fused = "fraction_mean", None
    if fused is None:
        estimate = np.mean([frac[v] for v in state])
        per_view = [hand_map_features(m[v]) for v in state]
        features = {k: np.mean([x[k] for x in per_view]) for k in NUMBERED[:4]}
    else:
        estimate = (fused > 0.5).sum() / n
        features = hand_map_features(fused)
    spreads = []
    for v in state:
        x = np.array(entries[v]["member_fraction_p50"])
        spreads.append(np.sqrt(np.mean((x - x.mean()) ** 2)))
    features["tta_spread"] = np.mean(spreads)
    bse, se = [v for v in state if v.startswith("bse_")], [v for v in state if v.startswith("se_")]
    if bse and se:
        features["disagree_frac"] = abs(np.mean([frac[v] for v in bse]) - np.mean([frac[v] for v in se]))
        masks = []
        for views in (bse, se):
            total = sum(aligned[v][0] * aligned[v][1] for v in views)
            count = sum(aligned[v][1].astype(int) for v in views)
            masks.append((np.where(count > 0, total / np.maximum(count, 1), 0.0) > 0.5, count > 0))
        both = masks[0][1] & masks[1][1]
        features["disagree_pixels"] = (masks[0][0] != masks[1][0])[both].sum() / both.sum()
    return estimate, mode, features


def load_region(cache, fold, seed, roi):
    d = cache / fold / f"seed{seed}"
    meta = read_json(d / "meta.json")
    return ({v: np.load(d / f"{roi}__{v}.npy") for v in VIEWS},
            {v: meta["entries"][f"{roi}__{v}"] for v in VIEWS})


@pytest.fixture(scope="module")
def e3hand(e3world):
    """Every calibration and held-out value of the e3world run, computed independently."""
    ds = Dataset(e3world["data"])
    index = [r["roi"] for r in ds.regions]
    cal, held, threshold_models = {}, {}, {}

    def starter(specimens, roi):
        key = tuple(sorted(specimens))
        if key not in threshold_models:
            threshold_models[key] = ThresholdModel("fitted").fit(
                [r for r in ds.regions if r["specimen"] in key], ds.image, ds.label)
        return threshold_models[key].predict(ds.image(roi, "bse_low"), "bse_low").features

    for held_out, train, test in ds.folds():
        fold = f"outer_{held_out}"
        training = sorted({r["specimen"] for r in train})
        for r in train:
            other = next(s for s in training if s != r["specimen"])
            maps, entries = load_region(e3world["cache"], f"inner_{other}", 0, r["roi"])
            shifts = e3_design(f"inner_{other}", 0, index.index(r["roi"]))["shifts"]
            lab = ds.label(r["roi"])
            for k, state in enumerate(STATES, 1):
                est, mode, feats = hand_state(maps, shifts, entries, state)
                cal[fold, k, r["roi"]] = {"specimen": r["specimen"], "inner_model": f"inner_{other}",
                                          "estimate": est, "mode": mode, "features": feats,
                                          "reference": lab.sum() / lab.size, "starter": starter([other], r["roi"])}
        for seed in (0, 1, 2):
            for r in test:
                maps, entries = load_region(e3world["cache"], fold, seed, r["roi"])
                shifts = e3_design(fold, seed, index.index(r["roi"]))["shifts"]
                lab = ds.label(r["roi"])
                for k, state in enumerate(STATES, 1):
                    est, mode, feats = hand_state(maps, shifts, entries, state)
                    held[seed, fold, k, r["roi"]] = {"estimate": est, "mode": mode, "features": feats,
                                                     "reference": lab.sum() / lab.size,
                                                     "starter": starter(training, r["roi"])}
    return {"calibration": cal, "heldout": held}


def test_e3_calibration_rows_match_hand_computation(e3world, e3hand):
    rows = read_csv(e3world["out"] / "calibration.csv")
    assert len(rows) == 3 * 3 * 8 == len(e3hand["calibration"])
    keys = [(r["fold"], int(r["state_index"])) for r in rows]
    assert keys == sorted(keys)
    for row in rows:
        fold, k, roi = row["fold"], int(row["state_index"]), row["roi"]
        e = e3hand["calibration"][fold, k, roi]
        held_out = fold.removeprefix("outer_")
        assert row["held_out_specimen"] == held_out and row["state"] == "+".join(STATES[k - 1])
        assert row["calibration_specimen"] == e["specimen"] != held_out
        assert row["inner_model"] == e["inner_model"]
        assert e["inner_model"] not in (f"inner_{held_out}", f"inner_{e['specimen']}")
        assert row["mode"] == e["mode"], (fold, k, roi)
        expected = {"estimate": e["estimate"], "reference_fraction": e["reference"],
                    "error_pp": 100 * abs(e["estimate"] - e["reference"]),
                    "signed_error_pp": 100 * (e["estimate"] - e["reference"]),
                    **dict(zip(rel.STARTER_FEATURES, e["starter"]))}
        for f in NUMBERED:
            if f in e["features"]:
                expected[f] = e["features"][f]
            else:
                assert row[f] == "" and k == 1, (f, k)
        for key, value in expected.items():
            assert float(row[key]) == pytest.approx(value, rel=1e-12, abs=1e-12), (fold, k, roi, key)
    assert {r["mode"] for r in rows} == {"single", "pixel", "fraction_mean"}


def hand_ridge(x, y):
    """Independent ridge: population std by hand, augmented least squares."""
    c = x.mean(0)
    s = np.maximum(np.sqrt(((x - c) ** 2).mean(0)), 1e-5)
    z = np.column_stack([np.ones(len(x)), (x - c) / s])
    root = np.diag(np.sqrt([1e-6] + [1.0] * x.shape[1]))
    return c, s, np.linalg.lstsq(np.vstack([z, root]), np.r_[y, np.zeros(x.shape[1] + 1)], rcond=None)[0]


def hand_loo(x, y):
    errors = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        if x is None:
            pred = y[keep].mean()
        else:
            c, s, beta = hand_ridge(x[keep], y[keep])
            pred = max(0.0, float(np.r_[1, (x[i] - c) / s] @ beta))
        errors.append(abs(pred - y[i]))
    return float(np.mean(errors))


def hand_select(table, y):
    feats = [f for f in NUMBERED if f in table]
    cands = [(f,) for f in feats] + [(a, b) for i, a in enumerate(feats) for b in feats[i + 1:]]
    scores = {c: hand_loo(np.column_stack([table[f] for f in c]), y) for c in cands}
    scores[()] = hand_loo(None, y)
    low = min(scores[c] for c in cands)
    best = min((c for c in cands if scores[c] <= low + 1e-12), key=lambda c: (len(c), cands.index(c)))
    fallback = ("disagree_frac",) if "disagree_frac" in feats else ()
    return (best if scores[best] < scores[fallback] - 1e-12 else fallback), best, cands, scores


def check_model(doc_model, x, y):
    if x is None:
        assert doc_model["constant"] and doc_model["coefficients"] == pytest.approx([np.mean(y)], abs=1e-12)
        return
    c, s, beta = hand_ridge(x, y)
    assert not doc_model["constant"]
    assert doc_model["center"] == pytest.approx(list(c), rel=1e-12, abs=1e-15)
    assert doc_model["scale"] == pytest.approx(list(s), rel=1e-12, abs=1e-15)
    assert doc_model["coefficients"] == pytest.approx(list(beta), rel=1e-8, abs=1e-9)


def check_risk_models(out):
    """Every number in risk_models.json re-derived independently from calibration.csv; returns
    (fold, state) -> (chosen model name, fallback used)."""
    doc = read_json(out / "risk_models.json")
    cal = read_csv(out / "calibration.csv")
    assert rel.FEATURES == NUMBERED and doc["features"] == list(NUMBERED)
    assert doc["starter_method"] == "fitted" and doc["tolerance_pp"] == 5.0 and doc["inner_seed"] == 0
    assert "run_time" not in doc
    chosen_names = {}
    for fold, f in doc["folds"].items():
        held_out = fold.removeprefix("outer_")
        assert held_out not in f["training_specimens"] and len(f["training_specimens"]) == 2
        assert {r["inner_model"] for r in f["calibration_regions"]} == {f"inner_{s}" for s in f["training_specimens"]}
        for k, state in enumerate(STATES, 1):
            s = f["states"]["+".join(state)]
            rows = [r for r in cal if r["fold"] == fold and int(r["state_index"]) == k]
            y = np.array([float(r["error_pp"]) for r in rows])
            table = {x: np.array([float(r[x]) for r in rows]) for x in NUMBERED if rows[0][x] != ""}
            chosen, best, cands, scores = hand_select(table, y)
            assert s["available_features"] == list(table) and s["has_disagreement"] == (k > 1)
            assert s["calibration_rois"] == [r["roi"] for r in rows] and len(rows) == 8
            assert s["calibration_error_pp"] == pytest.approx(list(y), abs=1e-12)
            assert s["calibration_range"] == {x: [v.min(), v.max()] for x, v in table.items()}
            assert [tuple(c["features"]) for c in s["candidates"]] == cands
            for c in s["candidates"]:
                assert c["loo_score_pp"] == pytest.approx(scores[tuple(c["features"])], rel=1e-9, abs=1e-10)
            assert tuple(s["chosen"]["model"]["features"]) == chosen, (fold, k)
            assert s["chosen"]["fallback_used"] == (chosen != best)
            assert s["chosen"]["best_candidate"] == ("+".join(best) or "M0")
            assert s["fallback"] == ("disagree_frac" if k > 1 else "M0")
            assert s["chosen"]["loo_score_pp"] == pytest.approx(scores[chosen], rel=1e-9, abs=1e-10)
            chosen_names[fold, "+".join(state)] = (s["chosen"]["model"]["name"], s["chosen"]["fallback_used"])
            check_model(s["chosen"]["model"], np.column_stack([table[x] for x in chosen]) if chosen else None, y)
            assert s["m0"]["loo_score_pp"] == pytest.approx(scores[()], rel=1e-12, abs=1e-12)
            check_model(s["m0"]["model"], None, y)
            starter = np.array([[float(r[x]) for x in rel.STARTER_FEATURES] for r in rows])
            check_model(s["starter"]["model"], starter, y)
            assert s["starter"]["loo_score_pp"] == pytest.approx(hand_loo(starter, y), rel=1e-9, abs=1e-10)
            if k == 1:
                assert s["disagree_frac_alone"] is None
            else:
                check_model(s["disagree_frac_alone"]["model"], table["disagree_frac"][:, None], y)
                assert s["disagree_frac_alone"]["loo_score_pp"] == pytest.approx(scores[("disagree_frac",)], rel=1e-9)
    return chosen_names


def test_e3_risk_models_match_an_independent_selection(e3world):
    names = {name for name, _ in check_risk_models(e3world["out"]).values()}
    assert "M0" not in names and len(names) > 1  # the planted signal is found


def hand_predict(model, values):
    if model["constant"]:
        return max(0.0, model["coefficients"][0])
    z = [1.0] + [(values[f] - c) / s for f, c, s in zip(model["features"], model["center"], model["scale"])]
    return max(0.0, float(np.dot(z, model["coefficients"])))


def test_e3_heldout_rows_match_hand_computation(e3world, e3hand):
    rows = read_csv(e3world["out"] / "heldout.csv")
    doc = read_json(e3world["out"] / "risk_models.json")
    cal = read_csv(e3world["out"] / "calibration.csv")
    assert len(rows) == 3 * 12 * 3 == len(e3hand["heldout"])
    keys = [(int(r["seed"]), r["fold"], int(r["state_index"])) for r in rows]
    assert keys == sorted(keys)
    predictions = read_csv(e3world["out"] / "heldout_predictions.csv")
    assert predictions == [{k: r[k] for k in evaluate.E3_PREDICTION_FIELDS} for r in rows]
    assert not set(evaluate.E3_TRUTH_FIELDS) & set(predictions[0])
    n_extrapolated = n_rare = 0
    for row in rows:
        seed, fold, k, roi = int(row["seed"]), row["fold"], int(row["state_index"]), row["roi"]
        e = e3hand["heldout"][seed, fold, k, roi]
        assert row["held_out_specimen"] == fold.removeprefix("outer_") == roi.rsplit("_", 1)[0]
        assert row["mode"] == e["mode"], (seed, fold, k, roi)
        same_mode = sum(c["fold"] == fold and int(c["state_index"]) == k and c["mode"] == e["mode"] for c in cal)
        assert flag(row["mode_rare"]) == (same_mode < 2), (seed, fold, k, roi)
        n_rare += flag(row["mode_rare"])
        error = 100 * abs(e["estimate"] - e["reference"])
        expected = {"estimate": e["estimate"], "reference_fraction": e["reference"], "error_pp": error,
                    "signed_error_pp": 100 * (e["estimate"] - e["reference"]),
                    **dict(zip(rel.STARTER_FEATURES, e["starter"])),
                    **{f: e["features"][f] for f in NUMBERED if f in e["features"]}}
        for key, value in expected.items():
            assert float(row[key]) == pytest.approx(value, rel=1e-12, abs=1e-12), (seed, fold, k, roi, key)
        within = error <= 5
        assert flag(row["within_tolerance"]) == within
        s = doc["folds"][fold]["states"][row["state"]]
        values = {**e["features"], **dict(zip(rel.STARTER_FEATURES, e["starter"]))}
        models = {"chosen": s["chosen"]["model"], "starter": s["starter"]["model"], "m0": s["m0"]["model"],
                  "disagree_frac": s["disagree_frac_alone"] and s["disagree_frac_alone"]["model"]}
        for name, model in models.items():
            if model is None:
                assert row[f"predicted_error_{name}_pp"] == row[f"accept_{name}"] == row[f"correct_{name}"] == ""
                continue
            hand = hand_predict(model, values)
            assert float(row[f"predicted_error_{name}_pp"]) == pytest.approx(hand, rel=1e-9, abs=1e-9)
            if abs(hand - 5) > 1e-6:
                assert flag(row[f"accept_{name}"]) == (hand <= 5)
            assert flag(row[f"correct_{name}"]) == (flag(row[f"accept_{name}"]) == within)
        assert row["chosen_model"] == s["chosen"]["model"]["name"]
        for f in NUMBERED:
            if f in s["chosen"]["model"]["features"]:
                lo, hi = s["calibration_range"][f]
                assert flag(row[f"extrapolated_{f}"]) == (not lo <= e["features"][f] <= hi)
                n_extrapolated += flag(row[f"extrapolated_{f}"])
            else:
                assert row[f"extrapolated_{f}"] == ""
    assert 0 < n_extrapolated < len(rows)
    assert all(not flag(r["mode_rare"]) for r in rows if r["mode"] == "single")  # all 8 calibration rows single
    assert 0 <= n_rare < len(rows)


def hand_numbers(rows, name):
    if rows[0][f"predicted_error_{name}_pp"] == "":
        return None
    pred = np.array([float(r[f"predicted_error_{name}_pp"]) for r in rows])
    actual = np.array([float(r["error_pp"]) for r in rows])
    accept = np.array([flag(r[f"accept_{name}"]) for r in rows])
    within = actual <= 5

    def rho(a, b):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = stats.spearmanr(a, b)[0]
        return None if np.isnan(value) else value

    folds = sorted({r["fold"] for r in rows})
    in_fold = {f: np.array([r["fold"] == f for r in rows]) for f in folds}
    per_fold = [rho(pred[in_fold[f]], actual[in_fold[f]]) for f in folds]
    specimens = sorted({r["held_out_specimen"] for r in rows})
    groups = [[i for i, r in enumerate(rows) if r["held_out_specimen"] == s] for s in specimens]
    accepted_maes = [actual[[i for i in g if accept[i]]].mean() for g in groups if accept[g].any()]
    return {
        "n_regions": len(rows),
        "mean_abs_pred_minus_actual_pp": np.mean(np.abs(pred - actual)),
        "spearman_pooled": rho(pred, actual),
        "spearman_within_fold": dict(zip(folds, per_fold)),
        "spearman_within_fold_mean": None if None in per_fold else np.mean(per_fold),
        "accepted_within": int((accept & within).sum()), "accepted_outside": int((accept & ~within).sum()),
        "rejected_within": int((~accept & within).sum()), "rejected_outside": int((~accept & ~within).sum()),
        "n_accepted": int(accept.sum()),
        "coverage": np.mean([accept[g].mean() for g in groups]),
        "mae_accepted_pp": np.mean(accepted_maes) if accepted_maes else None,
        "mae_all_pp": np.mean([actual[g].mean() for g in groups]),
    }


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == pytest.approx(b, rel=1e-12, abs=1e-12)


def test_e3_summary_and_h4_match_hand_computation(e3world):
    s = read_summary(e3world["out"])
    rows = read_csv(e3world["out"] / "heldout.csv")
    doc = read_json(e3world["out"] / "risk_models.json")
    names = ["+".join(x) for x in STATES]
    assert s["experiment"] == "E3" and s["seeds_evaluated"] == [0, 1, 2] and s["primary_seed"] == 0
    assert s["state_names"] == names and s["n_heldout_regions"] == 12 and s["synthetic_demo"]
    assert s["seed_note"] == "spread over outer seeds, risk models fitted on inner seed 0"
    hand = {}
    for seed in (0, 1, 2):
        for name in names:
            group = [r for r in rows if r["seed"] == str(seed) and r["state"] == name]
            assert len(group) == 12
            for m in MODELS:
                hand[seed, name, m] = h = hand_numbers(group, m)
                got = s["per_seed"][str(seed)][name][m]
                if h is None:
                    assert got is None and m == "disagree_frac" and name == "bse_low"
                    continue
                for key, value in h.items():
                    assert same(got[key], value), (seed, name, m, key, got[key], value)
                assert sum(got[k] for k in ("accepted_within", "accepted_outside", "rejected_within",
                                            "rejected_outside")) == 12
    assert any(hand[0, n, m]["spearman_pooled"] is not None for n in names for m in ("chosen", "starter"))
    assert hand[0, "bse_low", "m0"]["spearman_within_fold_mean"] is None  # constant within a fold
    for name in names:
        for m in MODELS:
            if hand[0, name, m] is None:
                assert m not in s["over_seeds"][name]
                continue
            for key in ("mean_abs_pred_minus_actual_pp", "accepted_outside", "coverage", "mae_all_pp"):
                values = [hand[seed, name, m][key] for seed in (0, 1, 2)]
                o = s["over_seeds"][name][m][key]
                assert same(o["min"], min(values)) and same(o["max"], max(values))
                assert all(same(o["by_seed"][str(seed)], values[seed]) for seed in (0, 1, 2))
    for fold in s["folds"]:
        for name in names:
            c, d = s["choices"][fold][name], doc["folds"][fold]["states"][name]
            assert c["model"] == d["chosen"]["model"]["name"] and c["fallback_used"] == d["chosen"]["fallback_used"]
            assert c["loo_pp"]["chosen"] == d["chosen"]["loo_score_pp"] and c["loo_pp"]["m0"] == d["m0"]["loo_score_pp"]
            assert c["loo_pp"]["starter"] == d["starter"]["loo_score_pp"]
            assert c["loo_pp"]["disagree_frac"] == (d["disagree_frac_alone"] or {}).get("loo_score_pp")
            assert c["n_selectable"] == (15 + 1 if name == "bse_low" else 28)  # candidates (+ M0 at stage 1)
            assert c["loo_pp"]["chosen"] <= min(x["loo_score_pp"] for x in d["candidates"]) + 1e-12
    cal = read_csv(e3world["out"] / "calibration.csv")
    modes = ("single", "pixel", "fraction_mean")
    for k, name in enumerate(names, 1):
        mc = s["mode_counts"][name]

        def count(group):
            return {m: sum(r["mode"] == m for r in group) for m in modes}

        cal_k = [r for r in cal if int(r["state_index"]) == k]
        assert mc["calibration"] == count(cal_k) and sum(mc["calibration"].values()) == 24
        assert mc["calibration_by_fold"] == {f: count([r for r in cal_k if r["fold"] == f]) for f in s["folds"]}
        for seed in ("0", "1", "2"):
            held = [r for r in rows if r["seed"] == seed and r["state"] == name]
            assert mc["heldout_by_seed"][seed] == count(held)
            assert mc["heldout_mode_rare_by_seed"][seed] == sum(flag(r["mode_rare"]) for r in held)
    assert s["mode_counts"]["bse_low"]["calibration"] == {"single": 24, "pixel": 0, "fraction_mean": 0}
    assert s["pre_score_sha256"] == {n: sha256_of(e3world["out"] / n) for n in evaluate.PRE_SCORE_FILES}
    assert s["definitions"]["ranking_number"] == "spearman_within_fold_mean"
    assert "intercepts" in s["definitions"]["spearman_pooled"] and "intercepts" in s["spearman_note"]
    h4 = s["h4"]
    assert "no verdict" in h4["note"] and set(h4["states"]) == set(names[1:])
    for name in names[1:]:
        for seed in (0, 1, 2):
            for m in ("disagree_frac", "starter", "m0"):
                got = h4["states"][name]["per_seed"][str(seed)][m]
                assert set(got) == set(evaluate.H4_METRICS)
                assert all(same(got[k], hand[seed, name, m][k]) for k in got)
        for fold in s["folds"]:
            d = doc["folds"][fold]["states"][name]
            assert h4["states"][name]["loo_score_pp_by_fold"][fold] == {
                "disagree_frac": d["disagree_frac_alone"]["loo_score_pp"],
                "starter": d["starter"]["loo_score_pp"], "m0": d["m0"]["loo_score_pp"]}
    assert "verdict" not in json.dumps(h4).replace("no verdict", "")


def test_e3_table(e3world):
    table = (e3world["out"] / "table_e3.md").read_text(encoding="utf-8")
    s = read_summary(e3world["out"])
    doc = read_json(e3world["out"] / "risk_models.json")
    rows = read_csv(e3world["out"] / "heldout.csv")
    lines = table.splitlines()
    assert lines[0].startswith("# E3") and "SYNTHETIC DATA" in table

    def cells(line):
        return [c.strip() for c in line.strip().strip("|").split("|")]

    choice_rows = [cells(line) for line in lines if line.startswith("| outer_")]
    assert len(choice_rows) == 9
    for c in choice_rows:
        d = doc["folds"][c[0].split(" ")[0]]["states"][c[1]]
        assert c[2] == d["chosen"]["model"]["name"] and c[3] == ("yes" if d["chosen"]["fallback_used"] else "no")
        dfa = d["disagree_frac_alone"]
        n_selectable = len(d["candidates"]) + (d["fallback"] == "M0")
        assert c[4:] == [f"{d['chosen']['loo_score_pp']:.3f}", str(n_selectable), f"{d['m0']['loo_score_pp']:.3f}",
                         "n/a" if dfa is None else f"{dfa['loo_score_pp']:.3f}", f"{d['starter']['loo_score_pp']:.3f}"]
    assert "Selection score (pp; minimum over N candidates, optimistic)" in table
    assert "| Spearman within-fold mean (ranking) | Spearman pooled (mixes folds) |" in table
    labels = {"chosen": "chosen", "disagree_frac": "disagree_frac alone", "starter": "starter features (3)", "m0": "M0"}
    perf = [cells(line) for line in lines if line.startswith("| bse_low") and cells(line)[1] in labels.values()]
    assert len(perf) == 3 + 4 + 4

    def fmt(x):
        return "n/a" if x is None else f"{x:.2f}"

    for c in perf:
        m = next(k for k, lab in labels.items() if lab == c[1])
        v = s["per_seed"]["0"][c[0]][m]
        assert c[2:] == [fmt(v["mean_abs_pred_minus_actual_pp"]), fmt(v["spearman_within_fold_mean"]),
                         fmt(v["spearman_pooled"]), str(v["accepted_within"]), str(v["accepted_outside"]),
                         str(v["rejected_within"]), str(v["rejected_outside"]),
                         f"{v['coverage']:.2f} ({v['n_accepted']}/12)", fmt(v["mae_accepted_pp"]), fmt(v["mae_all_pp"])]
    regions = [cells(line) for line in lines if line.startswith("| bse_low") and "synthetic_" in line]
    seed0 = sorted((r for r in rows if r["seed"] == "0"), key=lambda r: int(r["state_index"]))
    assert len(regions) == len(seed0) == 36
    for c, r in zip(regions, seed0):
        assert c == [r["state"], r["roi"], f"{float(r['estimate']):.4f}", f"{float(r['error_pp']):.2f}",
                     f"{float(r['predicted_error_chosen_pp']):.2f}", "yes" if flag(r["accept_chosen"]) else "no",
                     "yes" if flag(r["correct_chosen"]) else "no"]
    mode_rows = [cells(line) for line in lines if line.startswith("| bse_low") and " / " in line]
    assert len(mode_rows) == 3
    for c in mode_rows:
        mc = s["mode_counts"][c[0]]
        total = {m: sum(mc["heldout_by_seed"][x][m] for x in ("0", "1", "2")) for m in mc["calibration"]}
        assert c[1:] == [" / ".join(str(mc["calibration"][m]) for m in ("single", "pixel", "fraction_mean")),
                         " / ".join(str(mc["heldout_by_seed"]["0"][m]) for m in ("single", "pixel", "fraction_mean")),
                         " / ".join(str(total[m]) for m in ("single", "pixel", "fraction_mean")),
                         str(mc["heldout_mode_rare_by_seed"]["0"])]
    for note in (evaluate.CALIBRATION_NOTE, evaluate.MISMATCH_NOTE, evaluate.STARTER_NOTE, evaluate.RIDGE_NOTE,
                 evaluate.FRACTION_MEAN_NOTE, evaluate.SPEARMAN_NOTE, "spread over outer seeds, risk models fitted on inner seed 0",
                 "comparison only", "Ridge regression only", "mode_rare (heldout.csv)", "## (e) Fusion modes"):
        assert note in table
    assert lines[-1].startswith(f"prereg.md sha256 {s['preregistration']['sha256']}; evaluated ")
    spread = [line for line in lines if line.startswith("- bse_low")]
    assert len(spread) == 3 and all("(min-max)" in line for line in spread)


def test_e3_figures_are_written(e3world):
    from matplotlib.image import imread

    images = {}
    for name in ("figure3.png", "figure3_all_seeds.png"):
        path = e3world["out"] / name
        assert path.stat().st_size > 20_000
        images[name] = imread(path)
        assert images[name].shape[0] > 300 and images[name].shape[1] > 1.5 * images[name].shape[0]
        assert images[name].std() > 0.01  # not blank
    a, b = images["figure3.png"], images["figure3_all_seeds.png"]
    assert a.shape != b.shape or not np.array_equal(a, b)


def test_e3_defaults_and_starter_method():
    import inspect

    from reliable_sem import benchmark

    a = evaluate.parse_args(["e3"])
    assert a.states == ["bse_low", "bse_low+se_low", "bse_low+se_low+bse_high"]
    assert a.inner_seed == 0 and a.prereg == str(evaluate.PREREG_PATH) and a.out == "results/e3"
    assert evaluate.STARTER_METHOD == inspect.signature(benchmark.run).parameters["method"].default
    assert evaluate.TOLERANCE_PP is rel.TOLERANCE_PP


# ------------------------------------------------------------- E3 leakage


def test_e3_access_refuses_out_of_phase_reads(e3world):
    run = evaluate.start_run(e3world["data"], e3world["cache"], [0], False, e3world["prereg"])
    inner, outer = evaluate.e3_caches(run, e3world["cache"], 0, ["bse_low", "se_low", "bse_high"])
    fold, held_out, train, test = run.folds[1]
    assert (fold, held_out) == ("outer_synthetic_1", "synthetic_1")
    a = evaluate.E3Access(run.dataset, fold, held_out, train, test, e3world["cache"], 0, inner, outer[fold], 0.5)
    A, B = "synthetic_0", "synthetic_2"

    def refused(*calls):
        for call in calls:
            with pytest.raises(LeakageError):
                call()

    assert a.phase == "fit" and not hasattr(a, "dataset")  # the Dataset is held privately
    a.label("synthetic_0_1")
    a.image("synthetic_2_0", "se_high")
    prob, entry = a.inner(B, "synthetic_0_0", "bse_low")
    assert prob.dtype == np.float16 and len(entry["member_fraction_p50"]) == 8
    a.inner(A, "synthetic_2_3", "se_low")
    refused(lambda: a.label("synthetic_1_0"),  # held-out label
            lambda: a.image("synthetic_1_0", "bse_low"),  # held-out image
            lambda: a.inner("synthetic_1", "synthetic_0_0", "bse_low"),  # the held-out specimen's inner model
            lambda: a.inner(A, "synthetic_1_0", "bse_low"),  # an inner prediction on a held-out region
            lambda: a.inner(A, "synthetic_0_0", "bse_low"),  # a model on its own training region
            lambda: a.outer(0, "synthetic_1_0", "bse_low"),  # outer maps before the models are frozen
            lambda: a.label("not_a_region"),
            lambda: evaluate.e3_heldout(a, [0], STATES, {}, 0.5),  # a step-3 function in the fit phase
            lambda: evaluate.e3_score(a, []))
    with pytest.raises(ValueError):
        a.advance("score")  # no skipping
    a.advance("apply")
    a.outer(0, "synthetic_1_0", "bse_low")
    a.image("synthetic_1_0", "bse_low")
    # once the apply phase has started nothing can be fitted: no label, no training image, no inner map
    refused(lambda: a.label("synthetic_1_0"), lambda: a.label("synthetic_2_1"),
            lambda: a.image("synthetic_2_1", "bse_low"), lambda: a.inner(B, "synthetic_0_0", "bse_low"),
            lambda: a.outer(0, "synthetic_0_0", "bse_low"),
            lambda: evaluate.e3_heldout_threshold_model(a),
            lambda: evaluate.e3_calibration(a, STATES, 0.5))
    a.advance("score")
    assert a.label("synthetic_1_0").shape == (SIDE, SIDE)
    refused(lambda: a.label("synthetic_2_1"), lambda: a.image("synthetic_1_0", "bse_low"),
            lambda: a.outer(0, "synthetic_1_0", "bse_low"))
    with pytest.raises(ValueError):
        a.advance("fit")
    assert [x[:3] for x in a.log] == [
        ("fit", "label", "synthetic_0_1"), ("fit", "image", "synthetic_2_0"), ("fit", "inner", "synthetic_0_0"),
        ("fit", "inner", "synthetic_2_3"), ("apply", "outer", "synthetic_1_0"), ("apply", "image", "synthetic_1_0"),
        ("score", "label", "synthetic_1_0")]


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_e3_order_of_work(e3world, tmp_path, monkeypatch):
    """Every read during a real run, with the output files present at that moment; every
    Dataset.label call of the run (wrapped at class level) must come through E3Access.label."""
    out = tmp_path / "out"
    events, first_label_snapshot, inside, dataset_reads = [], [], [], []

    def wrap(kind, real):
        def wrapped(self, *args):
            roi = args[1] if kind in ("inner", "outer") else args[0]
            held = roi.rsplit("_", 1)[0] == self.held_out
            files = sorted(p.name for p in out.iterdir()) if out.exists() else []
            if kind == "label" and held and not first_label_snapshot:
                first_label_snapshot.append({"predictions": read_csv(out / "heldout_predictions.csv"),
                                             "sha": {n: sha256_of(out / n) for n in evaluate.PRE_SCORE_FILES}})
            events.append({"kind": kind, "fold": self.fold, "phase": self.phase, "roi": roi, "held": held,
                           "args": args, "files": files})
            inside.append((self.fold, self.phase, held))
            try:
                return real(self, *args)
            finally:
                inside.pop()
        return wrapped

    real_dataset_label = Dataset.label

    def dataset_label(self, roi):
        dataset_reads.append((roi, inside[-1] if inside else None))
        return real_dataset_label(self, roi)

    for kind in ("label", "image", "inner", "outer"):
        monkeypatch.setattr(evaluate.E3Access, kind, wrap(kind, getattr(evaluate.E3Access, kind)))
    monkeypatch.setattr(Dataset, "label", dataset_label)
    monkeypatch.setattr(evaluate, "e3_figures", lambda *a: [])  # not tested here; saves time
    assert e3(e3world["prereg"], e3world["data"], e3world["cache"], out, seeds=("0", "1")) == 0
    monkeypatch.undo()
    # every label the run read went through E3Access.label: training labels in the fit phase,
    # held-out labels in the score phase, nothing else
    assert dataset_reads and all(ctx is not None for _, ctx in dataset_reads), \
        [roi for roi, ctx in dataset_reads if ctx is None][:5]
    assert all(phase == ("score" if held else "fit") for _, (_, phase, held) in dataset_reads)
    assert sum(held for _, (_, _, held) in dataset_reads) == 12
    inner = [e for e in events if e["kind"] == "inner"]
    outer = [e for e in events if e["kind"] == "outer"]
    held_labels = [i for i, e in enumerate(events) if e["kind"] == "label" and e["held"]]
    assert len(inner) == 3 * 8 * 3 and len(outer) == 2 * 3 * 4 * 3 and len(held_labels) == 12
    for e in inner:
        model = e["args"][0]
        assert e["phase"] == "fit" and not e["held"] and model != e["fold"].removeprefix("outer_")
        assert e["roi"].rsplit("_", 1)[0] != model
    for e in outer:
        assert e["phase"] == "apply" and e["held"] and "risk_models.json" in e["files"]
    assert all(e["phase"] != "fit" for e in events if e["kind"] == "image" and e["held"])
    last_outer = max(i for i, e in enumerate(events) if e["kind"] == "outer")
    assert min(held_labels) > last_outer  # every prediction made before the first held-out label
    files_at_first = set(events[min(held_labels)]["files"])
    assert set(evaluate.PRE_SCORE_FILES) <= files_at_first and "heldout.csv" not in files_at_first
    assert all(events[i]["phase"] == "score" for i in held_labels)
    snapshot = first_label_snapshot[0]
    before, after = snapshot["predictions"], read_csv(out / "heldout.csv")
    assert list(before[0]) == list(evaluate.E3_PREDICTION_FIELDS)  # no truth column
    assert all(r["predicted_error_chosen_pp"] != "" for r in before)
    assert before == [{k: r[k] for k in evaluate.E3_PREDICTION_FIELDS} for r in after]
    assert list(after[0]) == list(evaluate.E3_HELDOUT_FIELDS) and all(r["error_pp"] != "" for r in after)
    # the three files were fixed before the first held-out label and never rewritten; the
    # summary records their hashes
    final = {n: sha256_of(out / n) for n in evaluate.PRE_SCORE_FILES}
    assert snapshot["sha"] == final == read_summary(out)["pre_score_sha256"]


def fold_part(out, fold, seed="0"):
    doc = read_json(out / "risk_models.json")
    rows = [r for r in read_csv(out / "heldout.csv") if r["fold"] == fold and r["seed"] == seed]
    return doc["folds"][fold], rows


TRUTH = ("reference_fraction", "error_pp", "signed_error_pp", "within_tolerance",
         "correct_chosen", "correct_disagree_frac", "correct_starter", "correct_m0")


def test_e3_heldout_labels_change_nothing_before_scoring(e3world, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "e3_figures", lambda *a: [])  # not tested here; saves time
    data = tmp_path / "demo"
    shutil.copytree(e3world["data"], data)
    for i in range(4):
        path = data / "labels" / f"synthetic_1_{i}.npy"
        lab = np.load(path)
        lab[: SIDE // 2] = ~lab[: SIDE // 2]
        np.save(path, lab)
    out = tmp_path / "out"
    e3(e3world["prereg"], data, e3world["cache"], out)
    fold = "outer_synthetic_1"
    doc_a, rows_a = fold_part(e3world["out"], fold)
    doc_b, rows_b = fold_part(out, fold)
    assert doc_a == doc_b
    assert len(rows_a) == len(rows_b) == 12
    for a, b in zip(rows_a, rows_b):
        assert {k: v for k, v in a.items() if k not in TRUTH} == {k: v for k, v in b.items() if k not in TRUTH}
        assert a["error_pp"] != b["error_pp"]  # the labels did change the scores
    other = fold_part(out, "outer_synthetic_0")[0]  # synthetic_1 is a training specimen there
    assert other != fold_part(e3world["out"], "outer_synthetic_0")[0]


def test_e3_held_out_specimens_inner_predictions_are_unused(e3world, tmp_path, monkeypatch):
    """Change inner_synthetic_1 (trained on the held-out specimen) and every inner prediction on
    synthetic_1's regions: fold outer_synthetic_1 must not change at all."""
    monkeypatch.setattr(evaluate, "e3_figures", lambda *a: [])  # not tested here; saves time
    ds = Dataset(e3world["data"])
    assert [r["specimen"] for r in ds.regions] == [f"synthetic_{i // 4}" for i in range(12)]
    cache = tmp_path / "cache"
    shutil.copytree(e3world["cache"], cache)

    def changed(fold, seed, i, lab):
        if fold == "inner_synthetic_1" or i // 4 == 1:
            return e3_maps(fold + "_changed", seed, i, lab)
        return e3_maps(fold, seed, i, lab)

    for s in ("synthetic_0", "synthetic_1", "synthetic_2"):
        write_fold_cache(e3world["data"], cache, f"inner_{s}", 0, make_maps=changed)
    assert not np.array_equal(np.load(cache / "inner_synthetic_0/seed0/synthetic_1_2__bse_low.npy"),
                              np.load(e3world["cache"] / "inner_synthetic_0/seed0/synthetic_1_2__bse_low.npy"))
    out = tmp_path / "out"
    e3(e3world["prereg"], e3world["data"], cache, out)
    fold = "outer_synthetic_1"
    assert fold_part(out, fold) == fold_part(e3world["out"], fold)
    for f in ("outer_synthetic_0", "outer_synthetic_2"):  # they do use those predictions
        assert fold_part(out, f)[0] != fold_part(e3world["out"], f)[0]


# ------------------------------------------------------------- E3 refusals


def test_e3_refusals(e3world, tmp_path):
    w = e3world
    with pytest.raises(SystemExit, match="refusing to evaluate"):
        e3(tmp_path / "PREREGISTRATION.md", w["data"], w["cache"], tmp_path / "a")
    used = tmp_path / "used"  # one shot: an --out that already holds anything is refused
    used.mkdir()
    (used / "old.txt").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        e3(w["prereg"], w["data"], w["cache"], used)
    assert [p.name for p in used.iterdir()] == ["old.txt"]
    with pytest.raises(SystemExit, match="not empty"):
        e3(w["prereg"], w["data"], w["cache"], used / "old.txt")
    cache = tmp_path / "cache"
    shutil.copytree(w["cache"], cache)
    gone = cache / "inner_synthetic_0" / "seed0" / "synthetic_2_1__se_low.npy"
    kept = gone.read_bytes()
    gone.unlink()
    with pytest.raises(SystemExit, match="incomplete cache") as err:
        e3(w["prereg"], w["data"], cache, tmp_path / "b")
    assert "inner_synthetic_0 seed 0: 1 of 33" in str(err.value) and "synthetic_2_1__se_low.npy" in str(err.value)
    gone.write_bytes(kept)
    gone = cache / "outer_synthetic_2" / "seed1" / "synthetic_2_3__se_high.npy"
    kept = gone.read_bytes()
    gone.unlink()
    with pytest.raises(SystemExit, match="seed 1: 1 of 51"):
        e3(w["prereg"], w["data"], cache, tmp_path / "c", seeds=("0", "1"))
    gone.write_bytes(kept)
    meta_path = cache / "inner_synthetic_1" / "seed0" / "meta.json"
    good = meta_path.read_text()
    for corruption, message in (("training", "training_rois"), ("members", "member_fraction_p50"),
                                ("seed", "seed")):
        meta = json.loads(good)
        if corruption == "training":
            meta["training_rois"] = meta["training_rois"][:3]
        elif corruption == "members":
            meta["entries"]["synthetic_2_0__se_low"]["member_fraction_p50"] = [0.1] * 7
        else:
            meta["seed"] = 3
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(SystemExit, match=message):
            e3(w["prereg"], w["data"], cache, tmp_path / "d")
    meta_path.write_text(good)
    assert not any((tmp_path / x).exists() for x in "abcd")
    meta = json.loads(good)
    meta["entries"]["synthetic_0_1__bse_high"]["fraction_p50"] += 0.01
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="map and meta.json disagree"):
        e3(w["prereg"], w["data"], cache, tmp_path / "e")
    for bad in (["se_low+bse_low"], ["bse_low", "bse_low"], ["bse_low+xyz"]):
        with pytest.raises(SystemExit, match="--states"):
            e3(w["prereg"], w["data"], w["cache"], tmp_path / "f", "--states", *bad)
    assert not (tmp_path / "f").exists()


def test_e3_custom_states(e3world, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()  # an existing but empty --out is accepted
    assert e3(e3world["prereg"], e3world["data"], e3world["cache"], out,
              "--states", "bse_low+bse_high", "bse_low") == 0
    assert "no state with both detectors" in capsys.readouterr().out
    s, doc = read_summary(out), read_json(out / "risk_models.json")
    assert s["state_names"] == ["bse_low+bse_high", "bse_low"] and s["h4"]["states"] == {}
    main = read_json(e3world["out"] / "risk_models.json")
    for fold, f in doc["folds"].items():
        st = f["states"]["bse_low+bse_high"]
        assert not st["has_disagreement"] and st["fallback"] == "M0" and st["disagree_frac_alone"] is None
        assert st["available_features"] == list(NUMBERED[:5])
        assert f["states"]["bse_low"] == main["folds"][fold]["states"]["bse_low"]
    rows = read_csv(out / "heldout.csv")
    assert len(rows) == 24 and all(r["disagree_frac"] == r["predicted_error_disagree_frac_pp"] == "" for r in rows)
    main_rows = [r for r in read_csv(e3world["out"] / "heldout.csv") if r["seed"] == "0" and r["state"] == "bse_low"]
    assert [r for r in rows if r["state"] == "bse_low"] == [{**r, "state_index": "2"} for r in main_rows]
    assert (out / "figure3.png").stat().st_size > 10_000


def cal_rows(out, fold, k):
    """Calibration rows of one fold and state as e3_fit receives them (numbers as floats)."""
    numeric = {"estimate", "reference_fraction", "error_pp", "signed_error_pp", *NUMBERED, *rel.STARTER_FEATURES}
    return [{key: (None if v == "" else float(v)) if key in numeric else v for key, v in r.items()}
            for r in read_csv(out / "calibration.csv") if r["fold"] == fold and int(r["state_index"]) == k]


def test_e3_fit_checks_its_calibration_rows(e3world):
    rows = cal_rows(e3world["out"], "outer_synthetic_1", 2)
    fit = evaluate.e3_fit(rows)
    assert len(rows) == 8 and fit["n_selectable"] == 28
    assert fit["mode_counts"] == {m: sum(r["mode"] == m for r in rows) for m in ("single", "pixel", "fraction_mean")}
    with pytest.raises(ValueError, match="8 distinct"):
        evaluate.e3_fit(rows[:7])
    with pytest.raises(ValueError, match="8 distinct"):
        evaluate.e3_fit(rows[:7] + [rows[0]])  # a repeated region
    with pytest.raises(ValueError, match="one fold and state"):
        evaluate.e3_fit(rows[:7] + [cal_rows(e3world["out"], "outer_synthetic_1", 3)[7]])
    held = dict(rows[7], roi="synthetic_1_0", calibration_specimen="synthetic_1", inner_model="inner_synthetic_0")
    for bad in (held,  # a region of the held-out specimen
                dict(rows[7], inner_model="inner_synthetic_1"),  # the held-out specimen's inner model
                dict(rows[7], inner_model=f"inner_{rows[7]['calibration_specimen']}")):  # its own inner model
        with pytest.raises(LeakageError):
            evaluate.e3_fit(rows[:7] + [bad])


FLAT_SHIFTS = {"se_low": (4, -3), "bse_high": (-5, 6), "se_high": (2, 2)}


def flat_maps(fold, seed, i, lab):
    """Calibration (inner) maps with known errors: bse_low is the label (0.9 / 0.1) plus
    SIDE^2 / 16 false-carbide pixels at 0.6, all at least 16 px from the border, so every
    region's bse_low error is 6.25 pp; the added views are exact label maps under fixed shifts,
    so fusion removes every false pixel and every fused state's error is 0."""
    rng = np.random.default_rng([sum(map(ord, fold)), seed, i, 2])
    interior = np.zeros(lab.shape, bool)
    interior[16:-16, 16:-16] = True
    low = np.where(lab, 0.9, 0.1)
    low.flat[rng.permutation(np.flatnonzero(~lab & interior))[:SIDE * SIDE // 16]] = 0.6
    maps = {"bse_low": low}
    for v in E3_ADDED:
        hi, lo = E3_CONTENT[v]
        maps[v] = displaced(np.where(lab, hi, lo), FLAT_SHIFTS[v], lo)
    return maps, e3_design(fold, seed, i)["members"]


@pytest.fixture(scope="module")
def e3flat(tmp_path_factory):
    """The e3world layout (outer seed 0), but every inner cache uses flat_maps: constant
    calibration errors, so no candidate can beat the fallback."""
    root = tmp_path_factory.mktemp("e3flat")
    data = build_demo(root / "demo")
    for specimen in ("synthetic_0", "synthetic_1", "synthetic_2"):
        write_fold_cache(data, root / "cache", f"outer_{specimen}", 0)
        write_fold_cache(data, root / "cache", f"inner_{specimen}", 0, make_maps=flat_maps)
    prereg = root / "prereg.md"
    prereg.write_text("stand-in for PREREGISTRATION.md\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "e3_figures", lambda *a: [])  # not tested here; saves time
        assert e3(prereg, data, root / "cache", root / "out") == 0
    return {"out": root / "out"}


def test_e3_m0_is_chosen_when_no_candidate_beats_it(e3flat):
    out = e3flat["out"]
    cal = [r for r in read_csv(out / "calibration.csv") if r["state"] == "bse_low"]
    assert len(cal) == 24 and all(float(r["error_pp"]) == 6.25 for r in cal)
    chosen = check_risk_models(out)  # the independent re-derivation agrees
    doc = read_json(out / "risk_models.json")
    for fold in doc["folds"]:
        assert chosen[fold, "bse_low"] == ("M0", True)
        c = doc["folds"][fold]["states"]["bse_low"]["chosen"]
        assert c["model"]["constant"] and c["model"]["coefficients"] == [6.25] and c["loo_score_pp"] == 0.0
        assert c["best_candidate"] == "uncertain_share" and "not strictly below the fallback M0" in c["reason"]
    rows = [r for r in read_csv(out / "heldout.csv") if r["state"] == "bse_low"]
    assert len(rows) == 12
    for r in rows:
        assert r["chosen_model"] == "M0" and float(r["predicted_error_chosen_pp"]) == 6.25
        assert r["predicted_error_chosen_pp"] == r["predicted_error_m0_pp"] and r["accept_chosen"] == "False"
    summary = read_summary(out)
    assert summary["per_seed"]["0"]["bse_low"]["chosen"]["n_accepted"] == 0
    assert summary["per_seed"]["0"]["bse_low"]["chosen"]["spearman_pooled"] is None  # constant prediction
    assert (out / "table_e3.md").read_text(encoding="utf-8").count("| bse_low | M0 | yes |") == 3


def test_e3_disagree_frac_fallback_is_chosen_on_a_tie(e3flat):
    out = e3flat["out"]
    cal = [r for r in read_csv(out / "calibration.csv") if r["state"] != "bse_low"]
    assert len(cal) == 48 and all(float(r["error_pp"]) == 0 and r["mode"] == "pixel" for r in cal)
    chosen = check_risk_models(out)
    doc = read_json(out / "risk_models.json")
    for fold in doc["folds"]:
        for name in ("bse_low+se_low", "bse_low+se_low+bse_high"):
            assert chosen[fold, name] == ("disagree_frac", True)
            s = doc["folds"][fold]["states"][name]
            assert s["chosen"]["best_candidate"] == "uncertain_share"
            assert "not strictly below the fallback disagree_frac" in s["chosen"]["reason"]
            assert s["m0"]["loo_score_pp"] == 0.0  # ties too, but M0 is not selectable here
    rows = [r for r in read_csv(out / "heldout.csv") if r["state"] != "bse_low"]
    assert len(rows) == 24 and all(r["chosen_model"] == "disagree_frac" for r in rows)
    assert all(r["predicted_error_chosen_pp"] == r["predicted_error_disagree_frac_pp"] for r in rows)
    assert (out / "table_e3.md").read_text(encoding="utf-8").count("| disagree_frac | yes |") == 6
