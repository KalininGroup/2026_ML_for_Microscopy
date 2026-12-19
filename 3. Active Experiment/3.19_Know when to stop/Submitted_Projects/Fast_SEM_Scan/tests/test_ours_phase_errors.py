"""CPU checks of ours.phase_errors (E6) on fabricated seven-class masks, prepared by the
starter's own prepare(), and a fabricated cache: per-class counts, shares and enrichment
against hand values, the near / bulk split against a brute-force distance, near + bulk =
all, pooled aggregation, blanks for undefined ratios, the starter's crop, the guards, no
torch import, the table and the figure. One guarded check compares the real raw masks with
the real labels (labels only; it never touches the cache)."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from reliable_sem.download import prepare
from ours import phase_errors as pe
from ours.common import REPO_ROOT, VIEWS, boundary_band, cache_dir, index_sha256

PALETTE_TEXT = """PALETTE = {
    "Austenite_AsCast": (0, 0, 255),      # Blue
    "FreshMartensite_AsCast": (0, 255, 255),  # Cyan
    "EutecticCarbides_all": (255, 0, 255),    # Magenta
    "TemperedMartensite_Q980_inclSecCarb": (135, 100, 65),  # Brown
    "SecondaryCarbides_Q980": (0, 255, 0),  # Green
    "TemperedMartensite_Q980_pure": (255, 255, 0),  # Yellow
    "RetainedAustenite_Q980_0h": (247, 148, 029),  # Orange
}
"""
NAMES = ["Austenite_AsCast", "FreshMartensite_AsCast", "EutecticCarbides_all",
         "TemperedMartensite_Q980_inclSecCarb", "SecondaryCarbides_Q980",
         "TemperedMartensite_Q980_pure", "RetainedAustenite_Q980_0h"]
RGB = [(0, 0, 255), (0, 255, 255), (255, 0, 255), (135, 100, 65), (0, 255, 0), (255, 255, 0), (247, 148, 29)]
CARBIDE = np.array([n == "EutecticCarbides_all" for n in NAMES])
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
PHASES = {
    ("AsCast", "Detail"): ["Austenite_AsCast", "EutecticCarbides_all", "FreshMartensite_AsCast"],
    ("AsCast", "Overview"): ["Austenite_AsCast", "EutecticCarbides_all", "FreshMartensite_AsCast"],
    ("Q980_0h_WC", "Detail"): ["TemperedMartensite_Q980_pure", "EutecticCarbides_all",
                               "SecondaryCarbides_Q980", "RetainedAustenite_Q980_0h"],
    ("Q980_0h_WC", "Overview"): ["TemperedMartensite_Q980_inclSecCarb", "EutecticCarbides_all",
                                 "RetainedAustenite_Q980_0h"],
    ("Q980_9h_AC", "Detail"): ["TemperedMartensite_Q980_pure", "EutecticCarbides_all", "SecondaryCarbides_Q980"],
    ("Q980_9h_AC", "Overview"): ["TemperedMartensite_Q980_inclSecCarb", "EutecticCarbides_all"],
}
NO_RETAINED = "Q980_0h_WC_Detail_Vilella"  # one region lacks a class its group has
FP_RATE = {"SecondaryCarbides_Q980": 0.25, "TemperedMartensite_Q980_inclSecCarb": 0.12}
CROP = 40
SEEDS = (0, 1, 2)


def regions():
    out = []
    for s in SPECIMENS:
        for field in ("Detail", "Overview"):
            for etchant in ("Nital", "Vilella"):
                out.append((s, field, etchant, f"{s}_{field}_{etchant}"))
    return out


def fabricate_raw(raw):
    """Seven-class masks (one per region, shared by its four views) and grey images, in the
    layout prepare() reads; frame sizes vary so the centring's floor division matters."""
    (raw / "Masks").mkdir(parents=True)
    (raw / "Images").mkdir()
    (raw / "Classes.txt").write_text(PALETTE_TEXT)
    rows, full = [], {}
    for i, (specimen, field, etchant, roi) in enumerate(regions()):
        rng = np.random.default_rng(i)
        h, w = 52 + i % 3, 61 + i
        phases = [p for p in PHASES[(specimen, field)] if not (roi == NO_RETAINED and p.startswith("Retained"))]
        smooth = ndimage.gaussian_filter(rng.normal(size=(h, w)), 3)
        bins = np.digitize(smooth, np.quantile(smooth, np.linspace(0, 1, len(phases) + 1)[1:-1]))
        cls = np.array([NAMES.index(p) for p in phases], np.uint8)[bins]
        full[roi] = cls
        rgb = np.array(RGB, np.uint8)[cls]
        grey = rng.integers(0, 256, (h, w), dtype=np.uint8)
        for j, view in enumerate(VIEWS):
            fid = 100 + 4 * i + j
            Image.fromarray(rgb).save(raw / "Masks" / f"{fid}_Mask.png")
            Image.fromarray(np.stack([grey] * 3, -1)).save(raw / "Images" / f"{fid}.png")
            rows.append({"file_id": str(fid), "roi": roi, "specimen": specimen, "view": view,
                         "dwell_s": "3e-07" if view.endswith("low") else "1e-05"})
    return rows, full


def cropped(full, region):
    top, left, h, w = region["crop_yxhw"]
    return full[region["roi"]][top : top + h, left : left + w]


def make_map(cls, label, rng, specimen, view, seed):
    """Label-like map with false carbide pixels at class-dependent rates, missed carbide
    pixels, a one-pixel boundary over-call for se_low and no false positive at all for
    AsCast bse_high."""
    rate = np.array([FP_RATE.get(n, 0.03) for n in NAMES])[cls] * (1 + 0.3 * seed)
    fp = ~label & (rng.random(cls.shape) < rate)
    fn = label & (rng.random(cls.shape) < 0.05 + 0.02 * VIEWS.index(view))
    if view == "se_low":
        fp |= ndimage.binary_dilation(label) & ~label
    if view == "bse_high" and specimen == "AsCast":
        fp[:] = False
    p = np.where(label, 0.9, 0.1)
    p[fp], p[fn] = 0.8, 0.2
    return p


def write_cache(data, root, full, seed):
    index = json.loads((data / "index.json").read_text())["regions"]
    for held_out in SPECIMENS:
        fold = f"outer_{held_out}"
        d = cache_dir(root, fold, seed)
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng([seed, sum(map(ord, held_out))])
        test = [r for r in index if r["specimen"] == held_out]
        entries = {}
        for r in test:
            cls = cropped(full, r)
            for view in VIEWS:
                p16 = make_map(cls, CARBIDE[cls], rng, held_out, view, seed).astype(np.float16)
                np.save(d / f"{r['roi']}__{view}.npy", p16)
                entries[f"{r['roi']}__{view}"] = {"roi": r["roi"], "view": view,
                                                  "fraction_p50": float((p16.astype(np.float32) > 0.5).mean())}
        meta = {"fold": fold, "seed": seed, "checkpoint": "synthetic", "checkpoint_sha256": "0" * 64,
                "created": {"local": "n/a", "utc": "n/a"}, "data_index_sha256": index_sha256(data),
                "predict_rois": [r["roi"] for r in test],
                "training_rois": [r["roi"] for r in index if r["specimen"] != held_out], "entries": entries}
        (d / "meta.json").write_text(json.dumps(meta))


def run(world, out, *, data=None, cache=None, prereg=None, seeds=SEEDS):
    return pe.main(["--data", str(data or world["data"]), "--raw", str(world["raw"]),
                    "--cache-root", str(cache or world["cache"]), "--seeds", *map(str, seeds),
                    "--out", str(out), "--prereg", str(prereg or world["prereg"])])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("e6")
    raw, data = root / "raw", root / "data"
    rows, full = fabricate_raw(raw)
    prepare(raw, data, rows, crop=CROP)  # the starter's own crop and labels
    for seed in SEEDS:
        write_cache(data, root / "cache", full, seed)
    prereg = root / "prereg.md"
    prereg.write_text("stand-in for PREREGISTRATION.md\n")
    w = {"root": root, "raw": raw, "data": data, "cache": root / "cache", "prereg": prereg,
         "full": full, "rows": rows, "out": root / "out"}
    assert run(w, w["out"]) == 0
    with (w["out"] / "phase_errors.csv").open(encoding="utf-8") as f:
        w["csv"] = list(csv.DictReader(f))
    with (w["out"] / "region_summary.csv").open(encoding="utf-8") as f:
        w["regions_csv"] = list(csv.DictReader(f))
    w["summary"] = json.loads((w["out"] / "summary.json").read_text(encoding="utf-8"))
    w["index"] = json.loads((data / "index.json").read_text())["regions"]
    return w


def num(s):
    return None if s == "" else float(s)


def brute_distance(label):
    """Distance from each pixel to the nearest pixel of the other class, by nearest-neighbour search."""
    d = np.full(label.shape, np.inf)
    for side in (True, False):
        src, dst = np.argwhere(label == side), np.argwhere(label != side)
        if len(src) and len(dst):
            d[label == side] = cKDTree(dst).query(src)[0]
    return d


def hand_stats(n, fp, fn):
    """Independent shares and ratios for one zone; None where undefined."""
    out = []
    for i in range(len(NAMES)):
        if CARBIDE[i]:
            tot, area_tot, count = fn.sum(), n[CARBIDE].sum(), fn[i]
        else:
            tot, area_tot, count = fp.sum(), n[~CARBIDE].sum(), fp[i]
        share = count / tot if tot else None
        area = n[i] / area_tot if area_tot else None
        out.append((share, area, share / area if share is not None and area else None))
    return out


def pooled(rows):
    n = np.zeros(len(NAMES), np.int64)
    fp, fn = n.copy(), n.copy()
    for r in rows:
        i = NAMES.index(r["class"])
        n[i] += int(r["n_pixels"])
        fp[i] += int(r["fp"])
        fn[i] += int(r["fn"])
    return n, fp, fn


# ------------------------------------------------------------- hand values


def test_counts_shares_enrichment_on_tiny_map():
    names = ["A", "C", "S", "Absent"]
    carbide = np.array([False, True, False, False])
    cls = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 2, 0], [2, 2, 0, 0]])
    pred = np.array([[1, 0, 1, 0], [0, 0, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0]], bool)
    zones = {z: np.ones(cls.shape, bool) if z == "all" or z.startswith("bulk") else np.zeros(cls.shape, bool)
             for z in pe.ZONES}
    c = pe.count_region(cls, pred, zones, carbide)
    assert c["all"]["n"].tolist() == [7, 4, 5, 0]
    assert c["all"]["fp"].tolist() == [1, 0, 3, 0]
    assert c["all"]["fn"].tolist() == [0, 1, 0, 0]
    a, carb, s, absent = pe.class_stats(c["all"], names, carbide)
    assert a["area_share"] == pytest.approx(7 / 16) and s["area_share"] == pytest.approx(5 / 16)
    assert a["fp_share"] == pytest.approx(1 / 4) and s["fp_share"] == pytest.approx(3 / 4)
    assert a["nonc_area_share"] == pytest.approx(7 / 12) and s["nonc_area_share"] == pytest.approx(5 / 12)
    assert a["enrichment"] == pytest.approx(3 / 7) and s["enrichment"] == pytest.approx(9 / 5)
    assert a["fn_share"] is None and a["fn_enrichment"] is None  # mirrored numbers only for carbide
    assert carb["fn_share"] == 1 and carb["carb_area_share"] == 1 and carb["fn_enrichment"] == 1
    assert carb["fp_share"] is None and carb["enrichment"] is None
    assert absent["n_pixels"] == 0 and absent["fp_share"] == 0 and absent["nonc_area_share"] == 0
    assert absent["enrichment"] is None  # 0 / 0
    assert pe.signed_split(c)["all"] == pytest.approx((4 - 1) / 16 * 100)
    assert pe.signed_split(c)["all"] == pytest.approx((pred.mean() - carbide[cls].mean()) * 100)


def test_undefined_ratios_are_none_and_blank(world):
    no_fp = pe.class_stats({"n": np.array([3, 2, 0]), "fp": np.zeros(3, int), "fn": np.array([0, 2, 0])},
                           ["A", "C", "B"], np.array([False, True, False]))
    assert [r["fp_share"] for r in no_fp] == [None, None, None]
    assert [r["enrichment"] for r in no_fp] == [None, None, None]
    assert no_fp[1]["fn_share"] == 1
    no_fn = pe.class_stats({"n": np.array([3, 0]), "fp": np.array([1, 0]), "fn": np.zeros(2, int)},
                           ["A", "C"], np.array([False, True]))
    assert no_fn[1]["fn_share"] is None and no_fn[1]["carb_area_share"] is None
    text = (world["out"] / "phase_errors.csv").read_text(encoding="utf-8").lower()
    text += (world["out"] / "region_summary.csv").read_text(encoding="utf-8").lower()
    assert "nan" not in text and "inf" not in text
    json.loads((world["out"] / "summary.json").read_text(), parse_constant=lambda c: pytest.fail(c))
    rows = world["csv"]
    absent = [r for r in rows if r["class"] == "SecondaryCarbides_Q980" and r["specimen"] == "AsCast"]
    assert absent and all(r["enrichment"] == "" and r["n_pixels"] == "0" for r in absent)
    no_fp_rows = [r for r in rows if r["specimen"] == "AsCast" and r["view"] == "bse_high"
                  and r["is_carbide"] == "False"]
    assert no_fp_rows and all(r["fp_share"] == "" and r["enrichment"] == "" for r in no_fp_rows)
    carb = [r for r in rows if r["is_carbide"] == "True"]
    assert all(r["fp_share"] == r["enrichment"] == r["nonc_area_share"] == "" for r in carb)


# --------------------------------------------------------------- distances


def test_distance_is_euclidean_to_the_other_class():
    label = np.zeros((11, 11), bool)
    label[5, 5] = True
    d = pe.boundary_distance(label)
    assert d[5, 5] == 1 and d[5, 7] == 2 and d[7, 6] == pytest.approx(5 ** 0.5)
    assert d[9, 8] == 5 and d[9, 9] == pytest.approx(32 ** 0.5)
    z = pe.zone_masks(label)
    assert z["near_k2"][5, 7] and z["bulk_k2"][7, 6]  # 2 is near, sqrt(5) is bulk
    assert z["near_k5"][9, 8] and z["bulk_k5"][9, 9]  # 5 is near, sqrt(32) is bulk
    # image edges are not boundaries: a carbide column on the left edge
    edge = np.zeros((5, 9), bool)
    edge[:, 0] = True
    assert pe.boundary_distance(edge)[:, 0].tolist() == [1] * 5
    assert pe.boundary_distance(edge)[:, 8].tolist() == [8] * 5
    # one class only: no boundary, every pixel bulk
    for flat in (np.zeros((4, 4), bool), np.ones((4, 4), bool)):
        z = pe.zone_masks(flat)
        assert z["bulk_k2"].all() and not z["near_k5"].any()
    rng = np.random.default_rng(3)
    for _ in range(3):
        lab = ndimage.gaussian_filter(rng.normal(size=(37, 45)), 2) > 0.1
        d = pe.boundary_distance(lab)
        np.testing.assert_allclose(d, brute_distance(lab), rtol=0, atol=1e-12)
        z = pe.zone_masks(lab)
        assert np.array_equal(z["near_k2"], boundary_band(lab, 2))  # the training ignore band
        for k in pe.KS:
            assert np.array_equal(z[f"near_k{k}"], d <= k) and np.array_equal(z[f"bulk_k{k}"], ~(d <= k))


# -------------------------------------------------------- end-to-end rows


def test_rows_match_independent_computation(world):
    rows = {(int(r["seed"]), r["roi"], r["view"], r["zone"], r["class"]): r for r in world["csv"]}
    assert len(rows) == len(world["csv"]) == len(SEEDS) * 12 * 4 * len(pe.ZONES) * len(NAMES)
    by_roi = {r["roi"]: r for r in world["index"]}
    regs = {(int(r["seed"]), r["roi"], r["view"]): r for r in world["regions_csv"]}
    assert len(regs) == len(SEEDS) * 12 * 4
    for (seed, roi, view), reg in regs.items():
        region = by_roi[roi]
        cls = cropped(world["full"], region)
        label = CARBIDE[cls]
        p = np.load(world["cache"] / f"outer_{region['specimen']}" / f"seed{seed}" / f"{roi}__{view}.npy")
        pred = p.astype(np.float64) > 0.5
        d = brute_distance(label)
        zones = {"all": np.ones(label.shape, bool)}
        for k in (2, 5):
            zones[f"near_k{k}"], zones[f"bulk_k{k}"] = d <= k, d > k
        field, etchant = roi.split("_")[-2:]
        for zone, z in zones.items():
            n = np.array([np.sum(z & (cls == i)) for i in range(len(NAMES))])
            fp = np.array([np.sum(z & (cls == i) & pred & ~label) for i in range(len(NAMES))])
            fn = np.array([np.sum(z & (cls == i) & ~pred & label) for i in range(len(NAMES))])
            for i, (share, area, enr) in enumerate(hand_stats(n, fp, fn)):
                r = rows[(seed, roi, view, zone, NAMES[i])]
                assert (r["fold"], r["specimen"], r["field"], r["etchant"]) == (
                    f"outer_{region['specimen']}", region["specimen"], field, etchant)
                assert r["is_carbide"] == str(bool(CARBIDE[i]))
                assert (int(r["n_pixels"]), int(r["fp"]), int(r["fn"])) == (n[i], fp[i], fn[i])
                assert num(r["area_share"]) == pytest.approx(n[i] / n.sum(), abs=1e-12)
                keys = ("fn_share", "carb_area_share", "fn_enrichment") if CARBIDE[i] else (
                    "fp_share", "nonc_area_share", "enrichment")
                for key, value in zip(keys, (share, area, enr)):
                    assert (num(r[key]) is None) == (value is None), (roi, view, zone, NAMES[i], key)
                    if value is not None:
                        assert num(r[key]) == pytest.approx(value, rel=1e-12, abs=1e-15)
        assert int(reg["fp"]) == np.sum(pred & ~label) and int(reg["fn"]) == np.sum(~pred & label)
        assert float(reg["reference_fraction"]) == pytest.approx(label.mean(), abs=1e-15)
        assert float(reg["predicted_fraction"]) == pytest.approx(pred.mean(), abs=1e-15)
        for k in (2, 5):
            near = zones[f"near_k{k}"]
            assert int(reg[f"n_near_k{k}"]) == near.sum()
            assert float(reg[f"signed_near_k{k}_pp"]) == pytest.approx(
                100 * (np.sum(near & pred & ~label) - np.sum(near & ~pred & label)) / label.size, abs=1e-12)


def test_near_plus_bulk_equals_all(world):
    rows = {(r["seed"], r["roi"], r["view"], r["zone"], r["class"]): r for r in world["csv"]}
    checked = 0
    for (seed, roi, view, zone, name), r in rows.items():
        if zone != "all":
            continue
        for k in (2, 5):
            near, bulk = rows[(seed, roi, view, f"near_k{k}", name)], rows[(seed, roi, view, f"bulk_k{k}", name)]
            for q in ("n_pixels", "fp", "fn"):
                assert int(near[q]) + int(bulk[q]) == int(r[q])
                checked += 1
    assert checked == len(SEEDS) * 12 * 4 * len(NAMES) * 2 * 3
    for reg in world["regions_csv"]:
        signed = float(reg["signed_error_pp"])
        assert signed == pytest.approx(100 * (float(reg["predicted_fraction"]) - float(reg["reference_fraction"])),
                                       abs=1e-9)
        assert signed == pytest.approx(100 * (int(reg["fp"]) - int(reg["fn"])) / int(reg["n_pixels"]), abs=1e-12)
        for k in (2, 5):
            assert float(reg[f"signed_near_k{k}_pp"]) + float(reg[f"signed_bulk_k{k}_pp"]) == pytest.approx(
                signed, abs=1e-12)
            for q in ("fp", "fn"):
                assert int(reg[f"{q}_near_k{k}"]) + int(reg[f"{q}_bulk_k{k}"]) == int(reg[q])
            assert int(reg[f"n_near_k{k}"]) + int(reg[f"n_bulk_k{k}"]) == int(reg["n_pixels"])
    se_low = [r for r in world["regions_csv"] if r["view"] == "se_low"]
    assert all(float(r["signed_near_k2_pp"]) > 0 for r in se_low)  # the boundary over-call is near


# ------------------------------------------------------------- aggregation


def test_aggregation_sums_counts_before_ratios():
    a = {z: {"n": np.array([10, 5, 10]), "fp": np.array([0, 0, 1]), "fn": np.array([0, 1, 0])} for z in pe.ZONES}
    b = {z: {"n": np.array([10, 5, 10]), "fp": np.array([99, 0, 0]), "fn": np.array([0, 0, 0])} for z in pe.ZONES}
    key = {"seed": 0, "view": "bse_low", "specimen": "Q980_9h_AC", "field": "Detail"}
    region_rows = [{**key, "roi": "a", "etchant": "Nital"}, {**key, "roi": "b", "etchant": "Vilella"}]
    counts = {(0, "a", "bse_low"): a, (0, "b", "bse_low"): b}
    agg = pe.aggregate(region_rows, counts, ["X", "C", "S"], np.array([False, True, False]))
    g = agg["by_specimen"][0]
    assert g["rois"] == ["a", "b"] and g["n_regions"] == 2 and len(agg["by_specimen_etchant"]) == 2
    s = pe.class_entry(g, "all", "S")
    assert s["fp"] == 1 and s["fp_share"] == pytest.approx(0.01)  # mean of the two shares would be 0.5
    assert s["nonc_area_share"] == pytest.approx(0.5) and s["enrichment"] == pytest.approx(0.02)
    assert g["signed_error_pp"] == pytest.approx(100 * (100 - 1) / 50)


def test_summary_aggregations_pool_csv_counts(world):
    rows, agg = world["csv"], world["summary"]["aggregations"]
    assert len(agg["by_specimen"]) == len(SEEDS) * 4 * 3
    assert len(agg["by_specimen_field"]) == len(agg["by_specimen_etchant"]) == len(SEEDS) * 4 * 6
    differs = 0
    for level, keys in pe.LEVELS.items():
        for g in agg[level]:
            members = [r for r in rows if int(r["seed"]) == g["seed"] and r["view"] == g["view"]
                       and all(r[k] == g[k] for k in keys)]
            assert sorted({r["roi"] for r in members}) == sorted(g["rois"])
            n_all = pooled([r for r in members if r["zone"] == "all"])[0]
            for zone in pe.ZONES:
                n, fp, fn = pooled([r for r in members if r["zone"] == zone])
                z = g["zones"][zone]
                assert (z["n_pixels"], z["fp"], z["fn"]) == (n.sum(), fp.sum(), fn.sum())
                assert [e["class"] for e in z["classes"]] == [NAMES[i] for i in range(len(NAMES)) if n_all[i]]
                for e in z["classes"]:
                    i = NAMES.index(e["class"])
                    share, area, enr = hand_stats(n, fp, fn)[i]
                    assert (e["n_pixels"], e["fp"], e["fn"]) == (n[i], fp[i], fn[i])
                    got = (e["fn_share"], e["carb_area_share"], e["fn_enrichment"]) if CARBIDE[i] else (
                        e["fp_share"], e["nonc_area_share"], e["enrichment"])
                    for x, y in zip(got, (share, area, enr)):
                        assert (x is None) == (y is None) and (x is None or x == pytest.approx(y, rel=1e-12))
                    per_region = [num(r["enrichment"]) for r in members
                                  if r["zone"] == zone and r["class"] == e["class"] and num(r["enrichment"]) is not None]
                    if enr is not None and per_region and abs(np.mean(per_region) - enr) > 1e-6:
                        differs += 1
            signed = 100 * (sum(int(r["fp"]) - int(r["fn"]) for r in members if r["zone"] == "all")) / n_all.sum()
            assert g["signed_error_pp"] == pytest.approx(signed, abs=1e-12)
            for k in (2, 5):
                assert g["signed_split_pp"][f"near_k{k}"] + g["signed_split_pp"][f"bulk_k{k}"] == pytest.approx(
                    g["signed_error_pp"], abs=1e-12)
    assert differs > 0  # the fabricated data has groups where the mean of ratios is not the pooled ratio


def test_h5_block(world):
    s = world["summary"]
    h5 = s["h5"]
    assert h5["view"] == "bse_low" and h5["seed"] == 0 and "no verdict" in h5["note"]
    heat = {(e["specimen"], e["field"]): e for e in h5["heat_treated"]}
    assert set(heat) == {(sp, f) for sp in ("Q980_0h_WC", "Q980_9h_AC") for f in ("Detail", "Overview")}
    for (specimen, field), e in heat.items():
        assert e["class"] == pe.H5_CLASS[field]
        assert set(e["zones"]) == {"all", "bulk_k2", "bulk_k5"}
        for zone, z in e["zones"].items():
            per_seed = {}
            for seed in SEEDS:
                g = pe.find_group(s["aggregations"], "by_specimen_field", seed, "bse_low",
                                  specimen=specimen, field=field)
                per_seed[seed] = pe.class_entry(g, zone, e["class"])
            for q in ("fp", "fp_share", "nonc_area_share", "enrichment"):
                assert z[q] == per_seed[0][q]
            for q in ("fp_share", "nonc_area_share", "enrichment"):
                vals = [per_seed[seed][q] for seed in SEEDS]
                assert z["over_seeds"]["min_max"][q]["min"] == min(vals)
                assert z["over_seeds"]["min_max"][q]["max"] == max(vals)
            others = [p for p in PHASES[(specimen, field)] if p != e["class"] and not p.startswith("Eutectic")]
            if others:  # fabricated: secondary-carbide classes get false positives at a higher rate
                assert z["enrichment"] > 1
            else:  # the only non-carbide class: share 1 of the false positives and of the area
                assert z["fp_share"] == z["nonc_area_share"] == z["enrichment"] == 1
    contrast = {(e["field"], e["class"]) for e in h5["as_cast_contrast"]}
    assert contrast == {(f, c) for f in ("Detail", "Overview") for c in ("Austenite_AsCast", "FreshMartensite_AsCast")}


# -------------------------------------------------------------------- crop


def test_crop_reproduces_the_starters_crop(world, tmp_path):
    classes = pe.read_palette(world["raw"])
    assert [c["class"] for c in classes] == NAMES and [c["rgb"] for c in classes] == RGB
    assert [c["is_carbide"] for c in classes] == CARBIDE.tolist()
    for crop, data in ((CROP, world["data"]), (55, tmp_path / "data55")):  # 55 > some frame heights
        if crop != CROP:
            prepare(world["raw"], data, world["rows"], crop=crop)
        index = json.loads((data / "index.json").read_text())["regions"]
        assert len(index) == 12
        for region in index:
            cls = pe.region_class_map(world["raw"], region, classes)
            label = np.load(data / "labels" / f"{region['roi']}.npy")
            assert cls.shape == label.shape and np.array_equal(CARBIDE[cls], label)
            assert np.array_equal(cls, cropped(world["full"], region))
    region = dict(index[0], crop_yxhw=[index[0]["crop_yxhw"][0] + 1, *index[0]["crop_yxhw"][1:]])
    with pytest.raises(SystemExit, match="centred window"):
        pe.region_class_map(world["raw"], region, classes)
    with pytest.raises(SystemExit, match="outside the class palette"):
        pe.class_index(np.array([[[1, 2, 3]]], np.uint8), classes)


REAL_RAW, REAL_DATA = REPO_ROOT / "data" / "raw", REPO_ROOT / "data" / "processed"


@pytest.mark.skipif(not (REAL_RAW / "Classes.txt").is_file() or not (REAL_DATA / "index.json").is_file(),
                    reason="real data absent")
def test_real_class_maps_reduce_to_real_labels():
    """Labels only: the real raw masks, cropped, equal data/processed/labels for all 12 regions."""
    classes = pe.read_palette(REAL_RAW)
    assert [c["class"] for c in classes] == NAMES
    assert [c["class"] for c in classes if c["is_carbide"]] == ["EutecticCarbides_all"]
    carbide = np.array([c["is_carbide"] for c in classes])
    index = json.loads((REAL_DATA / "index.json").read_text())["regions"]
    if any(not (REAL_RAW / "Masks" / f"{r['views']['bse_low']['file_id']}_Mask.png").is_file() for r in index):
        pytest.skip("real raw masks absent")
    assert len(index) == 12
    for region in index:
        cls = pe.region_class_map(REAL_RAW, region, classes)
        label = np.load(REAL_DATA / "labels" / f"{region['roi']}.npy").astype(bool)
        assert np.array_equal(carbide[cls], label), region["roi"]


# ---------------------------------------------------------------- refusals


def test_refuses_without_preregistration(world, tmp_path):
    assert pe.PREREG_PATH == REPO_ROOT / "PREREGISTRATION.md"
    assert pe.parse_args([]).prereg == str(pe.PREREG_PATH)
    with pytest.raises(SystemExit, match="refusing to evaluate"):
        run(world, tmp_path / "out", prereg=tmp_path / "PREREGISTRATION.md")
    assert not (tmp_path / "out").exists()


def test_refuses_incomplete_cache(world, tmp_path):
    cache = tmp_path / "cache"
    shutil.copytree(world["cache"], cache)
    (cache / "outer_Q980_0h_WC" / "seed1" / "Q980_0h_WC_Overview_Nital__se_high.npy").unlink()
    with pytest.raises(SystemExit, match="incomplete cache"):
        run(world, tmp_path / "out", cache=cache)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("corruption", ["seed", "leak", "stale"])
def test_refuses_bad_meta(world, tmp_path, corruption):
    cache = tmp_path / "cache"
    shutil.copytree(world["cache"], cache)
    d = cache / "outer_AsCast" / "seed0"
    meta = json.loads((d / "meta.json").read_text())
    if corruption == "seed":
        meta["seed"] = 4
    elif corruption == "leak":
        meta["training_rois"].append(meta["predict_rois"][0])
    else:
        meta["entries"]["AsCast_Detail_Nital__bse_low"]["fraction_p50"] += 0.01
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        run(world, tmp_path / "out", cache=cache)
    assert not (tmp_path / "out").exists()


def test_refuses_when_class_map_and_label_differ(world, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(world["data"], data)
    f = data / "labels" / "Q980_9h_AC_Detail_Vilella.npy"
    lab = np.load(f)
    lab[3, 4] = ~lab[3, 4]
    np.save(f, lab)
    with pytest.raises(SystemExit, match="differs from"):
        run(world, tmp_path / "out", data=data)


def test_does_not_import_torch():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import ours.phase_errors; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))")
    done = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT / "src")],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


# ----------------------------------------------------------------- outputs


def test_table_and_figure(world):
    out, s = world["out"], world["summary"]
    png = out / "figure5.png"
    assert png.stat().st_size > 10_000 and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(png) as im:
        assert min(im.size) > 300
    table = (out / "table_e6.md").read_text(encoding="utf-8")
    assert "IoU is limited by view-to-label offsets of up to about 20 pixels in some regions." in table
    assert pe.TEST_LABEL_SENTENCE in table
    assert "EutecticCarbides_all" in table and "(255, 0, 255)" in table
    assert "SecondaryCarbides_Q980 [H5]" in table and "TemperedMartensite_Q980_inclSecCarb [H5]" in table
    assert "Spread over seeds [0, 1, 2]" in table
    sha = hashlib.sha256(world["prereg"].read_bytes()).hexdigest()
    assert s["preregistration"]["sha256"] == sha
    assert table.rstrip().splitlines()[-1].startswith(f"prereg.md sha256 {sha}; evaluated ")
    assert all(f"| {roi} |" in table for _, _, _, roi in regions())
    assert s["label_check"].endswith("for 12 of 12 regions")
    assert s["seeds_evaluated"] == list(SEEDS) and s["primary_seed"] == 0
