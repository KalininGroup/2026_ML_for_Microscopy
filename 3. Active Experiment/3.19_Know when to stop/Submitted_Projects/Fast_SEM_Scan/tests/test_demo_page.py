"""demo/index.html: every number on the page equals the result files (read here again, without the build script).

Skips when the page has not been built (scripts/make_demo_page.py). Checks the per-field data the page's
JavaScript uses, every static number (`data-num` spans, including part 2, the blind test on new metal, against
results/e19_new_metal), that the JavaScript's tally formulas give the published 12-field totals, the order of the
parts, that no experiment code shows outside the Sources section, and that the page is self-contained and under 8 MB.
"""

import ast
import json
import math
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "demo" / "index.html"
TAU = 2.5
MINUS = "−"

pytestmark = pytest.mark.skipif(not PAGE.exists(), reason="demo/index.html not built")


@pytest.fixture(scope="module")
def page():
    return PAGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def data(page):
    m = re.search(r'<script type="application/json" id="demo-data">(.*?)</script>', page, re.S)
    return json.loads(m.group(1))


@pytest.fixture(scope="module")
def rows():
    r = pd.read_csv(ROOT / "results/e12_seed_agreement_rule/main_fields_rows.csv")
    return r[(r["set"] == "main") & (r["tau_pp"] == TAU)].set_index("roi")


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol)


def txt(x, nd=2, sign=False):
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace("-", MINUS)


def md_cells(path, label):
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        if line.startswith(f"| {label} |"):
            return [c.strip() for c in line.strip().strip("|").split("|")][1:]
    raise AssertionError(f"{label} not in {path}")


def test_size_and_self_contained(page):
    assert PAGE.stat().st_size < 8 * 1024 * 1024
    assert not re.search(r'<(script|img|link|iframe|source|video|audio)[^>]+(src|href)="(https?:)?//', page)
    assert "url(http" not in page and "@import" not in page
    assert "data/e19" not in page and "label_new_metal" not in page


def visible_text(html_text):
    """The page's text outside <script>, <style> and the Sources section, tags removed."""
    t = re.sub(r"<(script|style)\b.*?</\1>", " ", html_text, flags=re.S)
    t = re.sub(r'<section id="sources".*?</section>', " ", t, flags=re.S)
    return re.sub(r"<[^>]+>", " ", t)


def test_parts_in_order_and_plain(page):
    ids = re.findall(r'<section id="([a-z]+)"', page)
    assert ids == ["play", "newmetal", "trap", "shell", "limits", "sources"]
    nav = re.findall(r'<a href="#([a-z]+)"><b>(\d)</b>', page)
    assert nav == [("play", "1"), ("newmetal", "2"), ("trap", "3"), ("shell", "4"), ("limits", "5")]
    for sec, no in nav:
        assert re.search(rf'<section id="{sec}".*?<span class="no">{no}</span>', page, re.S), sec
    text = visible_text(page)
    assert not re.search(r"\bE\d{1,2}\b", text), re.search(r".{0,40}\bE\d{1,2}\b.{0,40}", text).group(0)
    assert not re.search(r"pending|not been run|not run yet", text, re.I)
    assert "Guitar" in text and "17952701" in text and "17722651" in text and "CC BY 4.0" in text


def test_fields_equal_rows(data, rows):
    fields = data["fields"]
    assert len(fields) == 12 and len({f["roi"] for f in fields}) == 12
    for f in fields:
        r = rows.loc[f["roi"]]
        for s in range(3):
            assert close(f["fast"][s], r[f"fast_fraction_seed{s}"])
            assert close(f["fused"][s], r[f"fused_fraction_seed{s}"])
        assert close(f["fast_est"], r["fast_estimate"])
        assert close(f["fast_range"], r["fast_range_pp"])
        assert close(f["fused_est"], sum(f["fused"]) / 3)
        if not pd.isna(r["fused_estimate"]):
            assert close(f["fused_est"], r["fused_estimate"])
            assert close(f["fused_range"], r["fused_range_pp"], 1e-6)
        assert f["decision"] == r["decision"]
        assert close(f["rule_final"], r["final_estimate"])
        assert f["rule_accepted"] == bool(r["accepted"]) and f["rule_slow"] == bool(r["slow_scan"])
        assert close(f["ref"], r["reference_fraction"])
        for c in ("cost_fast", "cost_slow", "cost_charged"):
            assert close(f[c], r[c])
        assert f["trap"] == (f["roi"] in ("Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella"))


def test_tally_formulas_give_the_published_totals(data):
    """The page's JavaScript tally (plain mean over fields done; beam = sum charged / sum fast), run here on the
    page's own field data for all 12 fields, must give the sweep and summary numbers."""
    F, tol = data["fields"], data["tol"]
    sw = pd.read_csv(ROOT / "results/e12_seed_agreement_rule/sweep.csv")
    h = sw[(sw["set"] == "main") & (sw["group"] == "all") & (sw["tau_pp"] == TAU)].iloc[0]
    err = sum(abs(f["rule_final"] - f["ref"]) * 100 for f in F) / 12
    beam = sum(f["cost_charged"] for f in F) / sum(f["cost_fast"] for f in F)
    wrong = sum(f["rule_accepted"] and abs(f["rule_final"] - f["ref"]) * 100 > tol for f in F)
    assert close(err, h["mae_all_pp"]) and close(beam, h["raw_beam"]) and wrong == h["wrong_accepts"]
    md = md_cells("results/e12_seed_agreement_rule/summary.md", "always slow BSE fused, mean of 3 seeds")
    s_err = sum(abs(f["fused_est"] - f["ref"]) * 100 for f in F) / 12
    s_beam = sum(f["cost_fast"] + f["cost_slow"] for f in F) / sum(f["cost_fast"] for f in F)
    assert (f"{s_err:.2f}", f"{s_beam:.2f}") == (md[2], md[4])


def test_static_numbers(page, data, rows):
    nums = data["nums"]
    spans = re.findall(r'<span class="num" data-num="([a-z0-9_]+)">(.*?)</span>', page)
    assert spans, "no numbers found"
    for key, text in spans:
        assert key in nums, key
        assert text == nums[key]["text"].replace("&", "&amp;"), (key, text)
    assert {k for k, _ in spans} == set(nums), "a sourced number is not on the page"

    want = {}
    sw = pd.read_csv(ROOT / "results/e12_seed_agreement_rule/sweep.csv")
    h = sw[(sw["set"] == "main") & (sw["group"] == "all") & (sw["tau_pp"] == TAU)].iloc[0]
    want.update(tau=f"{TAU:.1f}", tol="5", rule_wrong=str(h["wrong_accepts"]), rule_accepted=str(h["n_accepted"]),
                rule_err=txt(h["mae_all_pp"]), rule_beam=txt(h["raw_beam"]), rule_slow_scans=str(h["slow_scans"]))
    md = md_cells("results/e12_seed_agreement_rule/summary.md", "always slow BSE fused, mean of 3 seeds")
    want.update(slow_wrong=md[0], slow_err=md[2], slow_beam=f"{float(md[4]):.0f}")
    md = md_cells("results/e12_seed_agreement_rule/summary.md", "always fast BSE, mean of 3 seeds")
    want.update(fast_wrong=md[0], fast_err=md[2])
    acc = rows[rows["accepted"]]
    largest = float(acc["error_pp"].max())
    want.update(largest_acc=txt(largest), margin=txt(5 - largest))
    rows23 = pd.read_csv(ROOT / "results/e23_fresh_models/all_trios_rows.csv")
    for key in ("main", "other"):
        r23 = rows23[rows23["set"] == key]
        bad = r23[(r23["fast_estimate"] - r23["reference_fraction"]).abs() > 0.05]
        new = r23[(r23["trio"] == "3-4-5") & r23["decision"].str.startswith("accept")]
        want[f"fresh_{key}_acc"] = str(len(new))
        want[f"fresh_{key}_wrong"] = str(int(((new["final_estimate"] - new["reference_fraction"]).abs() > 0.05).sum()))
        want[f"caught_{key}"] = f"{100 * (bad['decision'] != 'accept_fast').mean():.0f} %"
    oth = pd.read_csv(ROOT / "results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv")
    oth = oth[(oth["tau_pp"] == TAU) & (oth["decision"].str.startswith("accept"))]
    want["other_largest"] = txt((100 * (oth["final_estimate"] - oth["reference_fraction"])).abs().max())
    nital, vil = rows.loc["AsCast_Overview_Nital"], rows.loc["AsCast_Overview_Vilella"]
    want.update(slow_cost_nital=f"{nital['cost_slow'] / nital['cost_fast']:.0f}",
                slow_cost_vilella=f"{vil['cost_slow'] / vil['cost_fast']:.0f}")
    idx = ROOT / "data/processed/index.json"
    if idx.exists():
        reg = {r["roi"]: r["views"] for r in json.loads(idx.read_text(encoding="utf-8"))["regions"]}
        want.update(dwell_fast_nital=f"{reg['AsCast_Overview_Nital']['bse_low']['dwell_s'] * 1e6:.1f}",
                    dwell_fast_vilella=f"{reg['AsCast_Overview_Vilella']['bse_low']['dwell_s'] * 1e6:.1f}",
                    dwell_slow=f"{reg['AsCast_Overview_Nital']['bse_high']['dwell_s'] * 1e6:.0f}")

    diag = pd.read_csv(ROOT / "results/e16_shells/diagnosis.csv").set_index(["model", "roi"])
    e16 = pd.read_csv(ROOT / "results/e16_shells/e12_main_fields_rows.csv")
    e16 = e16[(e16["set"] == "main") & (e16["tau_pp"] == TAU)].set_index("roi")
    for roi, k in (("Q980_9h_AC_Overview_Nital", "n"), ("Q980_9h_AC_Overview_Vilella", "v")):
        r = rows.loc[roi]
        want[f"trap_{k}_range"] = txt(r["fast_range_pp"])
        want[f"trap_{k}_err"] = txt(100 * (r["fast_estimate"] - r["reference_fraction"]), sign=True)
        want[f"trap_{k}_label"] = f"{100 * r['reference_fraction']:.1f} %"
        want[f"trap_{k}_read"] = f"{100 * r['fast_estimate']:.1f} %"
        want[f"trap_{k}_lightshare"] = f"{100 * diag.loc[('starter-only', roi), 'light_share_inner']:.0f} %"
        for model, tag in (("starter-only", "s"), ("E16", "p")):
            d = diag.loc[(model, roi)]
            want[f"trap_{k}_{tag}_mlight"] = f"{d['miss_light']:.0f} %"
            want[f"trap_{k}_{tag}_mdark"] = f"{d['miss_dark']:.0f} %"
            want[f"trap_{k}_{tag}_mlight_slow"] = f"{d['miss_light_slow']:.0f} %"
            want[f"trap_{k}_{tag}_efast"] = txt(d["err_fast"], sign=True)
            want[f"trap_{k}_{tag}_eslow"] = txt(d["err_slow"], sign=True)
        want[f"trap_{k}_p_range"] = txt(e16.loc[roi, "fast_range_pp"])
        want[f"trap_{k}_p_decision"] = e16.loc[roi, "decision"].replace("_", " ")

    e17 = json.loads((ROOT / "results/e17_combined/numbers.json").read_text(encoding="utf-8"))
    for key in ("starter", "e15", "e16", "e17"):
        want[f"other_wrong_{key}"] = str(e17["e12_at_named_tau"]["other_all"][key]["wrong_accepts"])
        want[f"main_wrong_{key}"] = str(e17["e12_at_named_tau"]["main"][key]["wrong_accepts"])
        want[f"fast_mae_{key}"] = txt(e17["e1"]["bse_low"][key]["mean_rows"])
    want["other_n"] = str(e17["e12_at_named_tau"]["other_all"]["starter"]["n"])
    assert [want[f"other_wrong_{k}"] for k in ("starter", "e15", "e16", "e17")] == ["0", "2", "2", "3"]

    inner = sw[(sw["set"] == "inner") & (sw["group"] == "all") & (sw["tau_pp"] == TAU)].iloc[0]
    want["inner_wrong"] = str(inner["wrong_accepts"])
    ir = pd.read_csv(ROOT / "results/e12_seed_agreement_rule/inner_rows.csv")
    ir = ir[(ir["tau_pp"] == TAU) & ir["accepted"] & (ir["error_pp"] > 5)].sort_values("roi")
    for i, r in enumerate(ir.itertuples()):
        want[f"inner_err_{i}"] = txt(r.signed_error_pp, sign=True)

    # part 2: the blind test on new metal, starter-only models, three readers x five images
    nm = pd.read_csv(ROOT / "results/e19_new_metal/score_readers.csv")
    nm = nm[nm["set"] == "starter"]
    assert len(nm) == 15 and not (nm["accepted"] & (nm["error_pp"] > 5)).any()
    assert (nm["accepted"] == (nm["range_pp"] <= TAU)).all()
    pct = lambda f: f"{100 * f:.1f} %"  # noqa: E731
    for row, g in nm.groupby("row"):
        want[f"nm_r{row}_label"] = pct(g["reference"].iloc[0])
        for x in g.itertuples():
            k = f"nm_r{row}_{x.fold.split('_', 1)[1].lower()}"
            want[f"{k}_read"] = pct(x.estimate)
            want[f"{k}_err"] = txt(x.signed_error_pp, sign=True)
            want[f"{k}_range"] = txt(x.range_pp)
    acc = nm[nm["accepted"]]
    bad = nm[nm["error_pp"] > 5]
    assert len(bad) == 1 and not bool(bad["accepted"].iloc[0])
    bad = bad.iloc[0]
    want.update(nm_n="15", nm_acc=str(len(acc)), nm_largest=txt(acc["error_pp"].max(), 1), nm_bad_n="1",
                nm_bad_err=f"{bad['error_pp']:.0f}", nm_bad_read=pct(bad["estimate"]), nm_bad_label=pct(bad["reference"]),
                nm_bad_range=txt(bad["range_pp"], 1))
    assert (want["nm_acc"], want["nm_largest"], want["nm_bad_read"], want["nm_bad_label"]) == ("11", "1.6", "29.1 %", "7.7 %")
    si = pd.read_csv(ROOT / "results/e19_new_metal/score_images.csv")
    si = si[(si["set"] == "starter") & (si["fold"] == bad["fold"]) & (si["page_id"] == bad["page_id"])].set_index("seed")
    for s in range(3):
        want[f"nm_bad_t{s + 1}"] = pct(si.loc[s, "fraction"])
    others = nm[(nm["page_id"] == bad["page_id"]) & (nm["fold"] != bad["fold"])].sort_values("fold")
    for i, x in enumerate(others.itertuples()):
        want[f"nm_bad_o{i}"] = pct(x.estimate)
    refused = nm[~nm["accepted"]]
    ok = refused[refused["error_pp"] <= 5]
    want.update(nm_refused=str(len(refused)), nm_refused_ok=str(len(ok)), nm_refused_ok_max=txt(ok["error_pp"].max(), 1))
    refs = nm.groupby("page_id")["reference"].first()
    want.update(nm_ref_min=pct(refs.min()), nm_ref_max=pct(refs.max()), nm_zero=str(int((100 * refs <= 5).sum())))
    v = json.loads((ROOT / "results/e19_new_metal/numbers.json").read_text(encoding="utf-8"))
    want.update(nm_mean_err=txt(v["verdict_starter_only"]["mean_error_pp"]), nm_iou=txt(v["verdict_starter_only"]["mean_iou"]),
                nm_iou_mark=f"{v['reading']['mean_iou_at_least']:.1f}", nm_err_mark=f"{v['reading']['mean_error_at_most_pp']:.0f}")

    tree = ast.parse((ROOT / "scripts/e16_shells.py").read_text(encoding="utf-8"))
    consts = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    preview = ast.literal_eval(consts["PREVIEW"])
    shell = {ast.literal_eval(k): v for k, v in zip(consts["SHELL"].keys, consts["SHELL"].values)}
    want["paint_p"] = f"{100 * ast.literal_eval(shell['p']):.0f} %"
    for i, k in enumerate((3, 1)):
        want[f"paint{i}_f"] = txt(preview[k][2])
        want[f"paint{i}_t"] = txt(preview[k][3])
        assert nums[f"paint{i}_delta"]["text"].isdigit()  # grey levels added: depends on the image

    unchecked = set(nums) - set(want)
    assert unchecked <= {"paint0_delta", "paint1_delta", "dwell_fast_nital", "dwell_fast_vilella", "dwell_slow"}, unchecked
    for key, text in want.items():
        if key not in nums:  # computed here but not shown on the page
            continue
        assert nums[key]["text"] == text, (key, nums[key]["text"], text)
        assert (ROOT / nums[key]["source"].split(" ")[0]).exists(), key
