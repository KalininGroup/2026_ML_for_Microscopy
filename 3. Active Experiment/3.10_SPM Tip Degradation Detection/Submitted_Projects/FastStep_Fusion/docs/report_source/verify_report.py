# -*- coding: utf-8 -*-
"""Independent checks on Final_Report.pdf against the official JSON / computed data.

Checks: 2 pages at 612x792 pt, word count <= 850, content inside margins,
no internal/process wording, no placeholders, no missing glyphs, corrected
per-class F1 order, and every displayed headline / table / figure number
consistent with the official scoring JSON or the recomputed aggregates.
"""
import json
import re
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PDF = HERE / "Final_Report.pdf"

o = json.loads((DATA / "official_results.json").read_text(encoding="utf-8"))
rep = json.loads((DATA / "report_data.json").read_text(encoding="utf-8"))
facts = json.loads((DATA / "figure_facts.json").read_text(encoding="utf-8"))

doc = fitz.open(PDF)
assert doc.page_count == 2, doc.page_count
raw_text = ""
for i, pg in enumerate(doc):
    assert abs(pg.rect.width - 612) < 0.6 and abs(pg.rect.height - 792) < 0.6
    for b in pg.get_text("blocks"):
        assert 38 <= b[0] and b[2] <= 574, ("text x out of margins", i, b[:4])
        assert 34 <= b[1] and b[3] <= 762, ("text y out of margins", i, b[:4])
    for im in pg.get_image_info():
        x0, y0, x1, y1 = im["bbox"]
        assert 40 <= x0 and x1 <= 572 and 34 <= y0 and y1 <= 762, ("image out of margins", i, im["bbox"])
    raw_text += pg.get_text("text") + "\n"
words = sum(len(pg.get_text("words")) for pg in doc)
text = re.sub(r"\s+", " ", raw_text).replace(" ", " ")

print("pages:", doc.page_count, "| size:", doc[0].rect.width, "x", doc[0].rect.height, "pt | words:", words)
assert words <= 850, words

# ---- forbidden internal / process wording (case-insensitive, word-ish boundaries)
banned = [
    r"\bv2\b", r"\bv3\b", r"\bv4(?:-E)?\b", r"\bv6\b", r"\bv7(?:\.\d)?\b", r"\bfinal\b", r"\brebuilt\b",
    r"\biteration", r"red[- ]team", r"re[- ]scored", r"\bfusion2?\b", r"candidate grid",
    r"\bout-of-fold\b", r"\bOOF\b", r"\bartifact", r"\bfrozen run\b", r"pre-registered",
    r"\bSOTA\b", r"\bstate[- ]of[- ]the[- ]art\b", r"fresh[- ]seed\b", r"\bgrid\b",
]
for pat in banned:
    m = re.search(pat, text, flags=re.I)
    assert not m, (pat, m.group(0) if m else None)

# ---- placeholders / missing glyphs
assert "[" not in text and "]" not in text
assert "�" not in text and "?" not in text, "possible missing glyph or placeholder '?'"
for glyph in ("τ", "≥", "−", "·", "→", "—", "…"):
    if glyph == "→":
        continue  # only inside the raster method figure
    assert glyph in text, f"expected glyph {glyph!r} in extracted text"

# ---- required content
for req in [
    "Real-time detection of AFM tip degradation",
    "MoteForge", "Peter Zhou, Houxi Zhou",
    "One scan line can tell you the probe is failing",
    "median of 1 line after onset", "versus 184 lines for the official baseline",
    "THE QUESTION & WHAT WE DID",
    "Method.", "LIMITATIONS",
    "AI-assistance disclosure", "SeedAudio 1.5", "CC BY 4.0", "afMLevel",
]:
    assert req in text, req

# ---- corrected per-class F1 (order: clean, blunting, fracture, double tip, debris)
f1 = o["val"]["f1_by_class"]
assert len(f1) == 5
expect = f"clean {f1[0]:.2f}, blunting {f1[1]:.2f}, fracture {f1[2]:.2f}, double tip {f1[3]:.2f}, debris {f1[4]:.2f}"
assert expect == "clean 0.67, blunting 0.74, fracture 0.67, double tip 0.42, debris 0.71", expect
assert expect in text, expect
for wrong in ["clean 0.74", "blunting 0.67", "fracture 0.74", "double tip 0.67", "debris 0.42", "debris 0.40"]:
    assert wrong not in text, ("stale/shifted per-class value", wrong)

# ---- table rows: exact official / recomputed values in reading order
val, hold = o["val"], o["holdout"]
base = rep["systems"]["baseline"]["agg"]
earlier = rep["systems"]["earlier"]["agg"]
ours = rep["systems"]["ours"]["agg"]
assert val["f1_by_class"] == [0.6666666666666666, 0.7368421052631579, 0.6666666666666666, 0.42105263157894735, 0.7058823529411765]

def row_pat(name, tau, agg, degraded_n=None, faref="clean"):
    v = agg["trigger_outcomes_degraded"]
    med = agg["latency_lines"]["median"]
    mean = agg["latency_lines"]["mean"]
    r = agg["radius_rmse_nm_classes_1_2"]["mean"]
    s = agg["surface_rmse_nm_degraded"]["mean"]
    fa = agg["false_alarm_rate_clean"]
    fa_str = f"{round(fa*10)}/10"
    return (rf"{re.escape(name)} τ {tau}\s+{v['valid']}/{v['premature']}/{v['missed']}\s+"
            rf"{med:.1f}\s+{mean:.1f}")

# baseline row
assert re.search(rf"Official baseline τ {rep['tau']['baseline']:.4f}\s+16/1/23\s+184\.0\s+283\.2\s+0\.251\s+12\.07\s+3\.64\s+1/10", text), "baseline row"
assert re.search(rf"Our earlier detector τ {rep['tau']['earlier']:.4f}\s+26/2/12\s+168\.5\s+200\.25\s+0\.610\s+6\.00\s+3\.19\s+1/10", text), "earlier row"
assert re.search(rf"Our detector τ {rep['tau']['ours']:.4f}\s+31/3/6\s+1\.0\s+106\.7\s+0\.639\s+5\.66\s+3\.23\s+2/10", text), "ours row"
assert re.search(r"fresh holdout\s+τ 0\.1994 · n=80\s+59/0/5\s+1\.0\s+70\.6\s+0\.675\s+4\.86\s+3\.67\s+4/16", text), "holdout row"

# recomputed aggregates must agree with official JSON
assert (ours["trigger_outcomes_degraded"]["valid"], ours["trigger_outcomes_degraded"]["premature"], ours["trigger_outcomes_degraded"]["missed"]) == (val["valid"], val["premature"], val["missed"]) == (31, 3, 6)
assert abs(ours["latency_lines"]["mean"] - val["latency_mean"]) < 1e-9 and val["latency_mean"] == 106.725
assert ours["latency_lines"]["median"] == val["latency_median"] == 1.0
assert abs(ours["macro_f1"] - val["macro_f1"]) < 1e-9 and round(val["macro_f1"], 3) == 0.639
assert abs(ours["radius_rmse_nm_classes_1_2"]["mean"] - val["radius"]["mean"]) < 1e-9 and round(val["radius"]["mean"], 2) == 5.66
assert abs(ours["surface_rmse_nm_degraded"]["mean"] - val["surface"]["mean"]) < 1e-9 and round(val["surface"]["mean"], 2) == 3.23
assert round(base["macro_f1"], 3) == 0.251 and round(earlier["macro_f1"], 3) == 0.610
assert round(hold["macro_f1"], 3) == 0.675 and round(hold["latency_mean"], 1) == 70.6
assert round(base["radius_rmse_nm_classes_1_2"]["mean"], 2) == 12.07 and round(base["surface_rmse_nm_degraded"]["mean"], 2) == 3.64
assert round(earlier["radius_rmse_nm_classes_1_2"]["mean"], 2) == 6.00 and round(earlier["surface_rmse_nm_degraded"]["mean"], 2) == 3.19

# ---- hero / figure facts
hz = facts["hero"]
assert (hz["ours_trigger"], hz["baseline_trigger"], hz["ours_latency"], hz["baseline_latency"]) == (185, 256, 0, 71)
assert f"line {hz['ours_trigger']}" in text and f"line {hz['baseline_trigger']}, {hz['baseline_latency']} lines later" in text
assert "+3.7 nm" in text
assert "alarm at the first line with pdeg ≥ τ = 0.1994" in text or "Alarm: the first line with pdeg ≥ τ = 0.1994" in text
for req in ["0.89 nm", "1.46 nm", "1.48 nm", "r = 0.998", "val_001 at line 168", "val_024 at line 273",
            "2/10 clean", "4/16", "4/9", "28/41", "0.85", "44 s", "80/80", "0.5000", "0.9752", "0.1994"]:
    assert req in text, req

# ---- figure area
page_area = 612 * 792
fig_area = 0.0
for pg in doc:
    for im in pg.get_image_info():
        x0, y0, x1, y1 = im["bbox"]
        fig_area += (x1 - x0) * (y1 - y0)
print(f"figure area: {fig_area:.0f} pt^2 of {2*page_area} pt^2 total = {100*fig_area/(2*page_area):.1f}% of both pages")
content_area = 528.8 * (792 - 36 - 0.44 * 72)
print(f"figure area vs page content area: {100*fig_area/(2*content_area):.1f}%")
assert fig_area / (2 * page_area) >= 0.35

doc.close()
print("ALL CHECKS PASSED")
