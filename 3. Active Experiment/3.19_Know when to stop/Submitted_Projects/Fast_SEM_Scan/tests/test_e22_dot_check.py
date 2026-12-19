"""E22: the point-count arithmetic on synthetic marks whose answers are known (half count, more than 30 unsure,
the standard-error choice, the reading), the export round trip and its refusals, the dot grid, the fused
per-pixel values on synthetic maps, and a check that the built page tells nothing about which image is which.
No test scores the 8 real images: synthetic marks only, written to temporary folders."""

import base64
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import e22_make_dot_page as P  # noqa: E402
import e22_score as E  # noqa: E402

PAGE = P.PAGE
HAVE_PAGE = PAGE.exists() and P.DOTS_CSV.exists() and P.IMAGES_CSV.exists()


# ---------------------------------------------------------------- arithmetic


def test_half_count():
    assert list(E.mark_values([1, 2, 3])) == [1.0, 0.0, 0.5]
    marks = [1] * 40 + [2] * 50 + [3] * 10
    est = E.estimates(E.mark_values(marks), np.zeros(100), 0.0)
    assert est["count"] == pytest.approx(0.45)
    with pytest.raises(ValueError):
        E.mark_values([1, 0, 2])
    with pytest.raises(ValueError):
        E.mark_values([1, None, 2])


def test_both_estimates_known_answer():
    rng = np.random.default_rng(1)
    v = rng.choice([0.0, 0.5, 1.0], size=100)
    m = rng.choice([0.0, 1 / 3, 2 / 3, 1.0], size=100)
    est = E.estimates(v, m, 0.40)
    assert est["count"] == pytest.approx(v.mean())
    assert est["se_count"] == pytest.approx(np.std(v, ddof=1) / 10)
    assert est["correction"] == pytest.approx(0.40 + (v - m).mean())
    assert est["se_correction"] == pytest.approx(np.std(v - m, ddof=1) / 10)


def test_standard_error_choice():
    rng = np.random.default_rng(2)
    lab = (rng.random(100) < 0.4).astype(float)
    # the models agree with the person except at 3 dots: the differences spread less -> correction
    m = lab.copy()
    m[:3] = 1 - m[:3]
    est = E.estimates(lab, m, 0.38)
    assert est["se_correction"] < est["se_count"] and est["main"] == "correction"
    assert est["main_estimate"] == est["correction"]
    # the models are unrelated to the person: the differences spread more -> count
    est = E.estimates(lab, rng.random(100).round(), 0.38)
    assert est["se_count"] < est["se_correction"] and est["main"] == "count"
    # a tie goes to the count
    est = E.estimates(lab, np.zeros(100), 0.5)
    assert est["se_count"] == est["se_correction"] and est["main"] == "count"
    # no label is involved in the choice: the same marks and model values give the same choice
    assert E.estimates(lab, m, 0.0)["main"] == E.estimates(lab, m, 0.9)["main"] == "correction"


def test_more_than_30_unsure_is_no_answer():
    assert E.answered([3] * 30 + [1] * 70)
    assert not E.answered([3] * 31 + [1] * 69)
    lab = np.ones(100)
    r_ok = E.image_result([3] * 30 + [1] * 70, np.ones(100), lab, 1.0, 1.0)
    r_no = E.image_result([3] * 31 + [2] * 69, np.ones(100), lab, 1.0, 1.0)
    assert r_ok["answered"] and not r_no["answered"] and r_no["n_edge"] == 31
    # the image with no answer is left out of the reading even though its error is huge
    rd = E.reading([r_ok, r_no])
    assert rd["n"] == 1


def row(err_main, err_model, answered=True):
    return {"answered": answered, "error_main_estimate_pp": err_main, "error_model_final_pp": err_model}


def test_reading_fixed_in_advance():
    assert E.reading([row(2, 6), row(3, 4), row(4, 9)])["verdict"] == "helps"
    assert E.reading([row(2, 6), row(9, 9), row(1, 9)])["verdict"] == "helps"          # one image over 5 is allowed
    assert E.reading([row(6, 9), row(7, 9), row(1, 9)])["verdict"] == "does not help"  # two over 5
    assert E.reading([row(5.5, 9), row(5.5, 9)])["verdict"] == "does not help"         # mean over 5
    assert E.reading([row(3, 2), row(3, 2)])["verdict"] == "does not help"             # not lower than the model's
    assert E.reading([row(3, 3)])["verdict"] == "does not help"                        # equal is not lower
    assert E.reading([row(1, 9, answered=False)])["verdict"] == "does not help"        # nothing answered
    assert E.reading([row(1, 9), row(50, 1, answered=False)])["verdict"] == "helps"    # unanswered left out


def disks(n=1024, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    lab = np.zeros((n, n), bool)
    for _ in range(40):
        cy, cx, r = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(20, 90)
        lab |= np.hypot(yy - cy, xx - cx) < r
    return lab


def test_image_result_on_a_synthetic_image():
    lab = disks()
    official = float(lab.mean())
    dots = P.grid_dots(31.5, 77.25)
    ys, xs = [d[2] for d in dots], [d[1] for d in dots]
    at = lab[ys, xs]
    perfect_marks = [1 if a else 2 for a in at]
    model = np.where(at, 1.0, 0.0)
    r = E.image_result(perfect_marks, model, at.astype(float), 0.30, official)
    assert r["count"] == pytest.approx(at.mean()) == pytest.approx(r["perfect_count"])
    assert r["agree_share_decided"] == 1.0 and r["count_minus_perfect_pp"] == 0
    assert r["correction"] == pytest.approx(0.30)  # model equals the marks at every dot
    assert r["error_model_final_pp"] == pytest.approx(abs(30 - 100 * official))
    # the person calls 5 carbide dots "not carbide" and 4 "edge": the table counts them
    marks = list(perfect_marks)
    carb = [i for i, a in enumerate(at) if a]
    for i in carb[:5]:
        marks[i] = 2
    for i in carb[5:9]:
        marks[i] = 3
    r = E.image_result(marks, model, at.astype(float), 0.30, official)
    assert r["not_carbide_on_label_carbide"] == 5 and r["edge_on_label_carbide"] == 4
    assert r["decided"] == 96
    assert r["count_minus_perfect_pp"] == pytest.approx(-(5 + 4 * 0.5))
    assert r["error_count_pp"] == pytest.approx(abs(100 * (r["count"] - official)))


# ---------------------------------------------------------------- dots and fusion


def test_dot_grid_and_order():
    order, offsets = P.order_and_offsets()
    assert sorted(order) == list(range(8)) and P.order_and_offsets() == (order, offsets)
    assert all(0 <= v < P.CELL for o in offsets for v in o)
    for ox, oy in offsets:
        dots = P.grid_dots(ox, oy)
        assert [d[0] for d in dots] == list(range(1, 101))
        xs = sorted({d[1] for d in dots})
        ys = sorted({d[2] for d in dots})
        assert len(xs) == len(ys) == 10 and min(xs) >= 0 and max(xs) < 1024 and max(ys) < 1024
        assert set(np.diff(xs)) <= {102, 103} and set(np.diff(ys)) <= {102, 103}
        assert dots[1][1] > dots[0][1] and dots[10][2] > dots[0][2]  # row by row
    assert P.grid_dots(0.0, 0.0)[0][1:] == (0, 0)
    assert P.grid_dots(102.399, 102.399)[-1][1:] == (1023, 1023)


def test_fused_pixel_values_average_to_the_fraction():
    pytest.importorskip("cv2")
    lab = disks(256, seed=3).astype(np.float32)
    rng = np.random.default_rng(4)
    fast = np.clip(lab * 0.8 + 0.1 + rng.normal(0, 0.05, lab.shape), 0, 1).astype(np.float16)
    slow = np.roll(fast, (3, -2), axis=(0, 1))
    v, f = E.seed_pixel_values(fast, slow)
    assert f.mode == "pixel" and float(v.mean()) == f.fraction
    assert set(np.unique(v)) <= {0.0, 1.0}
    noise = rng.random(lab.shape).astype(np.float16)  # nothing to align to: the fallback
    v, f = E.seed_pixel_values(fast, noise)
    assert f.mode == "fraction_mean" and float(v.mean()) == pytest.approx(f.fraction, abs=1e-12)
    assert set(np.unique(v)) <= {0.0, 0.5, 1.0}


# ---------------------------------------------------------------- export


def synthetic_fixed():
    _, offsets = P.order_and_offsets(seed=99)
    dots = P.all_dots(offsets)
    images = [{"image": str(k), "png_sha256": f"{k:064x}"} for k in range(1, 9)]
    by = {k: [d for d in dots if d["image"] == k] for k in range(1, 9)}
    return {"dots": by, "images": images, "set_id": P.page_set_id([i["png_sha256"] for i in images], dots)}


def all_marks(seed=5):
    rng = np.random.default_rng(seed)
    return {k: [int(x) for x in rng.choice([1, 2, 3], size=100, p=[0.4, 0.5, 0.1])] for k in range(1, 9)}


def write(tmp_path, obj, name="export.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_export_round_trip(tmp_path):
    fx, marks = synthetic_fixed(), all_marks()
    p = write(tmp_path, E.export_like_page(marks, fx, annotator="A. Person", synthetic=False))
    got = E.read_export(p, fx, require_complete=True)
    assert got["marks"] == marks and got["annotator"] == "A. Person" and got["seen_before"] == "no"
    assert got["n_events"] == 800 and all(not v for v in got["missing"].values())
    # undo and re-marking in the log still replay to the same marks
    o = json.loads(p.read_text())
    o["events"] += [["t", 1, 1, marks[1][0], 3, "mark"], ["t", 1, 1, 3, marks[1][0], "undo"]]
    assert E.read_export(write(tmp_path, o, "b.json"), fx, require_complete=True)["marks"] == marks


def test_export_refusals(tmp_path):
    fx, marks = synthetic_fixed(), all_marks()
    good = E.export_like_page(marks, fx, synthetic=False)

    def refused(obj, complete=True):
        with pytest.raises(SystemExit):
            E.read_export(write(tmp_path, obj, "x.json"), fx, require_complete=complete)

    with pytest.raises(SystemExit):
        E.read_export(tmp_path / "missing.json", fx, require_complete=False)
    (tmp_path / "bad.json").write_text("not json")
    with pytest.raises(SystemExit):
        E.read_export(tmp_path / "bad.json", fx, require_complete=False)
    o = json.loads(json.dumps(good)); o["format"] = "something else"; refused(o, False)
    o = json.loads(json.dumps(good)); o["page_set_id"] = "000000000000"; refused(o, False)
    o = json.loads(json.dumps(good)); o["images"][2]["dots"][5]["x"] += 1; refused(o, False)
    o = json.loads(json.dumps(good)); o["images"][2]["png_sha256"] = "0" * 64; refused(o, False)
    o = json.loads(json.dumps(good)); o["images"][0]["dots"][0]["mark"] = 4; refused(o, False)
    o = json.loads(json.dumps(good)); o["images"][0]["dots"][0]["mark"] = {1: 2, 2: 1, 3: 1}[marks[1][0]]; refused(o, False)  # log no longer replays
    o = json.loads(json.dumps(good)); o["annotator"] = ""; refused(o)
    o = json.loads(json.dumps(good)); o["seen_before"] = None; refused(o)
    refused(E.export_like_page(marks, fx, synthetic=True))  # test files are never scored
    part = {k: list(v) for k, v in marks.items()}
    part[4][17] = None
    partial = E.export_like_page(part, fx, synthetic=False)
    refused(partial)                                        # scoring needs all 800 dots
    got = E.read_export(write(tmp_path, partial, "p.json"), fx, require_complete=False)  # check-only is fine
    assert got["missing"][4] == [18]


def test_page_export_format_matches_the_scorer():
    t = P.TEMPLATE.read_text(encoding="utf-8")
    assert f"'{E.FORMAT}'" in t
    for key in ("page_set_id", "png_sha256", "seen_before", "active_seconds", "marked_at", "half_count_code: 3",
                "events: events.slice()", "user_agent", "exported_at"):
        assert key in t
    assert "'1': 'carbide', '2': 'not carbide', '3': 'on the edge or cannot tell'" in t


def test_refuses_without_a_real_export(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        E.main([str(tmp_path / "nothing_here.json")])
    if not HAVE_PAGE:
        pytest.skip("page not built")
    fx = E.load_fixed(rebuild=False)
    p = write(tmp_path, E.export_like_page(all_marks(), fx, synthetic=True))

    def must_not_run(*a, **k):
        raise AssertionError("labels or maps were read")

    monkeypatch.setattr(E, "label_at_dots", must_not_run)
    monkeypatch.setattr(E, "model_at_dots", must_not_run)
    monkeypatch.setattr(E, "check_crops", lambda images: None)
    with pytest.raises(SystemExit, match="synthetic"):
        E.main([str(p), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
    assert E.main([str(p), "--check-only", "--out", str(tmp_path / "out")]) == 0


def test_outputs_on_synthetic_rows(tmp_path):
    lab = disks(seed=7)
    rows = []
    for k in range(1, 9):
        dots = P.grid_dots(10.0 * k, 5.0 * k)
        at = lab[[d[2] for d in dots], [d[1] for d in dots]].astype(float)
        marks = [1 if a else 2 for a in at]
        marks[:k * 5] = [3] * (k * 5)  # image 7 and 8: more than 30 unsure
        r = E.image_result(marks, at, at, 0.33, float(lab.mean()))
        r.update({"image": k, "item": "x", "sem": "synthetic", "specimen": "s", "roi": "synthetic field",
                  "active_seconds": 100, "fused_modes": "pixel/pixel/pixel", "slow_shift_dy_dx": "+0,+0",
                  "slow_image_to_label_offset": "n/a"})
        rows.append(r)
    export = {"path": "synthetic.json", "sha256": "0" * 64, "annotator": "synthetic", "seen_before": "no",
              "seen_notes": "", "exported_at": "now", "n_events": 800}
    rd = E.write_outputs(rows, export, tmp_path)
    assert rd["n"] == 6
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Image 7 (35), Image 8 (40)" in text and rd["verdict"].upper() in text
    assert (tmp_path / "e22_dot_check.png").stat().st_size > 10000
    assert len((tmp_path / "scores.csv").read_text().splitlines()) == 9


# ---------------------------------------------------------------- the page tells nothing


def test_leak_checker_finds_planted_leaks():
    rows = [{"item": "138+137", "reference_fraction": "0.3254079818725586", "final_estimate": "0.408",
             "fast_estimate": "0.47", "fused_estimate": "0.408", "roi": "AsCast_Overview_Vilella",
             "specimen": "AsCast", "sem": "VEGA3 XMH"}]
    png = base64.b64encode(P.png_bytes(np.full((4, 4), 137, np.uint8))).decode()
    clean = '<p>Image 1</p><script>var PAGE={"dots":[[137,412]],"src":"data:image/png;base64,' + png + '"}</script>'
    assert P.leak_problems(clean, rows) == []
    for planted in ("Vilella", "file 137", "32.54", "0.325", "zeiss", "a model", "url(x.png)", "https://x"):
        assert P.leak_problems(clean + planted, rows), planted
    assert P.leak_problems(P.TEMPLATE.read_text(encoding="utf-8")) == []
    assert P.leak_problems(clean.replace(png, "QUJD"), rows)  # not a PNG


@pytest.mark.skipif(not HAVE_PAGE, reason="page not built (run scripts/e22_make_dot_page.py)")
def test_built_page_leaks_nothing():
    from PIL import Image
    html = PAGE.read_text(encoding="utf-8")
    assert P.leak_problems(html, P.select_rows()) == []
    m = re.search(r"var PAGE = (\{.*?\});\n", html)
    page = json.loads(m.group(1))
    fx = E.load_fixed(rebuild=False)
    assert page["set_id"] == fx["set_id"] and page["dots_per_image"] == 100
    key = {int(r["image"]): r for r in P.read_csv(P.IMAGES_CSV)}
    assert [im["name"] for im in page["images"]] == [f"Image {k}" for k in range(1, 9)]
    for im in page["images"]:
        k = im["image"]
        assert set(im) == {"image", "name", "png_sha256", "src", "dots"}
        assert im["dots"] == [[d["x"], d["y"]] for d in fx["dots"][k]]
        png = base64.b64decode(im["src"].split(",", 1)[1])
        assert P.png_chunks(png) == ["IHDR"] + ["IDAT"] * (len(P.png_chunks(png)) - 2) + ["IEND"]
        assert P.sha256_hex(png) == im["png_sha256"] == key[k]["png_sha256"]
        a = np.asarray(Image.open(io.BytesIO(png)))
        assert a.shape == (1024, 1024) and a.dtype == np.uint8
        assert P.sha256_hex(a.tobytes()) == key[k]["crop_sha256"]  # exactly the scored crop, pixel for pixel
    visible = re.sub(r"<script>.*</script>", "", html, flags=re.S)
    assert "Image 9" not in html and not re.search(r"\d{3}\+\d{3}", visible)
    assert len(html.encode()) < 12e6
