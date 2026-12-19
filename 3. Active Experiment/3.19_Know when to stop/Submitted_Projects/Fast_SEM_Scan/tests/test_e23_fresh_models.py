"""CPU checks of scripts/e23_fresh_models.py (E23, logs/e23_choices_before_run.md) and of its independent check
scripts/e23_verify.py, on fabricated numbers only (no data, labels, maps or models): counting wrong accepts over
the 20 trios, the three predictions, the verdict of the fixed reading (each of its three outcomes), the guard that
stops when E12 is not reproduced, the input guards on the other-microscope rows, and that the verifier's plain
pandas rule agrees with the rule module on the same rows."""

import csv
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("cv2")  # ours.fuse needs OpenCV

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e23 = load("e23_fresh_models")
ver = load("e23_verify")

FIELDS = [f"{s}_{k}_{e}" for s in ("AsCast", "Q980_0h_WC", "Q980_9h_AC") for k in ("Detail", "Overview")
          for e in ("Nital", "Vilella")]
SHELL_A, SHELL_B = e23.SHELL_FIELDS
REF = 0.25  # fractions exact in binary


def item(roi, fast, fused=None, set_name="main", ref=REF, item_id=None, sem="Helios NanoLab"):
    """fast / fused: six per-seed fractions (or one value for all six)."""
    fast = [fast] * 6 if isinstance(fast, float) else fast
    fused = [ref] * 6 if fused is None else ([fused] * 6 if isinstance(fused, float) else fused)
    return {"set": set_name, "specimen": roi.rsplit("_", 2)[0], "fold": "outer_" + roi.rsplit("_", 2)[0], "roi": roi,
            "item": item_id or roi, "sem": sem, "reference": ref, "cost_fast": 1.0, "cost_slow": 25.0,
            "fast": dict(enumerate(fast)), "fused": dict(enumerate(fused)), "modes": {s: "pixel" for s in range(6)}}


def main_set(**changes):
    """12 fields, every seed exact on both scans, except the fields given."""
    return [changes.get(f, item(f, REF)) for f in FIELDS]


def other_set(*extra):
    return [item(SHELL_B, REF, set_name="other", item_id="2+1", sem="VEGA3 XMH"), *extra]


# ---------------------------------------------------------------- the rule on a trio


def test_apply_trio_uses_the_trio_seeds_and_the_inclusive_limit():
    it = item("AsCast_Detail_Nital", [REF, REF, REF, 0.28125, REF, REF])  # seed 3 is 3.125 points off
    r = e23.apply_trio([it], (0, 1, 2), 2.5)[0]
    assert (r["decision"], r["error_pp"], r["trio"], r["trio_kind"]) == ("accept_fast", 0.0, "0-1-2", "old")
    r = e23.apply_trio([it], (3, 4, 5), 2.5)[0]
    assert (r["decision"], r["slow_scan"], r["trio_kind"]) == ("accept_slow", True, "fresh")
    assert r["cost_charged"] == 26.0
    assert e23.apply_trio([it], (3, 4, 5), 3.125)[0]["decision"] == "accept_fast"  # "at most" includes the limit
    assert e23.kind((0, 3, 5)) == "mixed" and len(e23.TRIOS) == 20


def test_trio_counts_and_where_wrong_accepts_fall():
    # every seed 6.25 points off on a shell field and agreeing -> a wrong accept in all 20 trios;
    # seeds 3-5 agree 7.8125 points off on another field where seeds 0-2 are right -> only trio 3-4-5 accepts it
    main = main_set(**{SHELL_A: item(SHELL_A, 0.3125),
                       "AsCast_Detail_Vilella": item("AsCast_Detail_Vilella", [REF] * 3 + [0.328125] * 3)})
    table, rows_by = e23.trio_table({"main": main, "other": other_set()})
    assert e23.trio_counts(table, "main") == {"0": 0, "1": 19, "2+": 1}
    assert e23.trio_counts(table, "other") == {"0": 20, "1": 0, "2+": 0}
    fresh = [t for t in table if t["trio"] == "3-4-5" and t["set"] == "main"][0]
    assert fresh["wrong_accepts"] == 2 and set(fresh["wrong_rois"].split(";")) == {SHELL_A, "AsCast_Detail_Vilella"}
    # the mixed trios send AsCast_Detail_Vilella to the slow scan (range 7.8 points), 3-4-5 and 0-1-2 do not
    assert e23.slow_counts(rows_by)["AsCast_Detail_Vilella"] == 18
    v_label, _ = e23.verdict(rows_by[(e23.FRESH, "main")], rows_by[(e23.FRESH, "other")])
    assert v_label == "Fails"


# ---------------------------------------------------------------- predictions


def preds(main, other):
    _, rows_by = e23.trio_table({"main": main, "other": other})
    return {p["id"]: p["holds"] for p in e23.evaluate_predictions(rows_by)}


def test_predictions_true_and_false():
    # seeds 4 and 5 read 12.5 points high: the 16 trios holding one of them go to the slow scan, the 4 trios of
    # seeds 0-3 accept the (right) fast reading
    split = [REF] * 4 + [0.375] * 2
    slow3 = {f: item(f, split) for f in e23.OLD_SLOW_FIELDS}
    p = preds(main_set(**slow3, **{SHELL_A: item(SHELL_A, 0.3125)}), other_set())
    assert p == {"1a": True, "1b": True, "2": True, "3": True}
    # no wrong accept at all: 1a holds (nothing outside the Overviews), 1b does not
    p = preds(main_set(**slow3), other_set())
    assert (p["1a"], p["1b"]) == (True, False)
    # another field sent to the slow scan by all 20 trios -> 2 fails; a wrong accept elsewhere -> 1a fails
    always = [0.125, REF, 0.375] * 2  # every trio holds two different values
    p = preds(main_set(**slow3, AsCast_Overview_Vilella=item("AsCast_Overview_Vilella", always),
                       Q980_0h_WC_Detail_Nital=item("Q980_0h_WC_Detail_Nital", 0.3125)), other_set())
    assert (p["1a"], p["2"]) == (False, False)
    # the fresh trio accepts a bad fast scan from another microscope -> 3 fails
    bad = item("AsCast_Detail_Nital", [REF] * 3 + [0.375] * 3, set_name="other", item_id="4+3", sem="Zeiss Gemini")
    assert preds(main_set(**slow3), other_set(bad))["3"] is False


# ---------------------------------------------------------------- verdict: the three outcomes


def row(roi, error_pp, accepted=True):
    return {"roi": roi, "error_pp": error_pp, "accepted": accepted}


def test_verdict_holds_up():
    label, _ = e23.verdict([row(SHELL_A, 4.9), row("AsCast_Detail_Nital", 9.0, accepted=False)], [row(SHELL_B, 5.0)])
    assert label == "Holds up"  # 5.0 is within tolerance; an unanswered field is never a wrong accept


def test_verdict_holds_up_except_where_explained():
    label, text = e23.verdict([row(SHELL_A, 5.2)], [row(SHELL_B, 7.0), row("AsCast_Detail_Nital", 1.0)])
    assert label == "Holds up except where explained" and "2 wrong accepts" in text


def test_verdict_fails():
    label, _ = e23.verdict([row(SHELL_A, 6.0)], [row("Q980_9h_AC_Detail_Vilella", 5.01)])
    assert label == "Fails"


# ---------------------------------------------------------------- reproduction guard


def fake_scores(main, other):
    def m(t):
        return {"wrong_accepts": t[0], "n_accepted": t[1], "n": t[2], "mae_accepted_pp": t[3], "raw_beam": t[4]}
    return {"main": m(main), "other": m(other)}


def test_reproduction_guard_passes_and_stops():
    ok = fake_scores((0, 12, 12, 1.9749, 7.2512), (0, 27, 35, 2.0301, 7.2149))
    assert len(e23.reproduction_guard(ok)) == 2
    for bad in (fake_scores((1, 12, 12, 1.97, 7.25), (0, 27, 35, 2.03, 7.21)),
                fake_scores((0, 12, 12, 1.97, 7.25), (0, 26, 35, 2.03, 7.21)),
                fake_scores((0, 12, 12, 1.98, 7.25), (0, 27, 35, 2.03, 7.21))):
        with pytest.raises(SystemExit, match="E12 not reproduced"):
            e23.reproduction_guard(bad)
    assert issubclass(e23.ReproductionError, SystemExit)


def test_evaluate_stops_before_any_fresh_number_when_e12_is_not_reproduced():
    with pytest.raises(e23.ReproductionError):
        e23.evaluate(main_set(), other_set(), Path("unused"))


# ---------------------------------------------------------------- input guards (other microscopes)


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def other_csvs(tmp_path, ref_shift=0.0, drop_seed=None):
    e12_rows, fresh = [], []
    for i in range(35):
        fid = f"{2 * i + 2}+{2 * i + 1}"
        base = {"item": fid, "specimen": "AsCast", "fold": "outer_AsCast", "roi": "AsCast_Detail_Nital",
                "sem": "VEGA3 XMH", "reference_fraction": REF, "cost_fast": 1.0, "cost_slow": 25.0}
        e12_rows.append({**base, "tau_pp": 2.5, "decision": "accept_fast",
                         **{f"fast_fraction_seed{s}": REF for s in range(3)},
                         **{f"fused_fraction_seed{s}": REF for s in range(3)},
                         **{f"fused_mode_seed{s}": "pixel" for s in range(3)}})
        for s in (3, 4, 5):
            if s == drop_seed and i == 0:
                continue
            fresh.append({**base, "reference_fraction": REF + (ref_shift if i == 0 else 0.0), "seed": s,
                          "fast_fraction": 0.5, "fused_fraction": 0.375, "fused_mode": "pixel",
                          "checkpoint_sha256": "x"})
    write(tmp_path / "e12.csv", e12_rows)
    write(tmp_path / "fresh.csv", fresh)
    return tmp_path / "fresh.csv", tmp_path / "e12.csv"


def test_other_items_load_all_six_seeds(tmp_path):
    fresh, e12_rows = other_csvs(tmp_path)
    items = e23.load_other_items(fresh, e12_rows, check_checkpoints=False)
    assert len(items) == 35 and sorted(items[0]["fast"]) == list(range(6))
    assert items[0]["fast"][4] == 0.5 and items[0]["fused"][5] == 0.375 and items[0]["fast"][0] == REF


def test_other_items_refuse_a_changed_reference_or_a_missing_seed(tmp_path):
    fresh, e12_rows = other_csvs(tmp_path, ref_shift=1e-6)
    with pytest.raises(SystemExit, match="reference"):
        e23.load_other_items(fresh, e12_rows, check_checkpoints=False)
    fresh, e12_rows = other_csvs(tmp_path, drop_seed=4)
    with pytest.raises(SystemExit, match="seeds"):
        e23.load_other_items(fresh, e12_rows, check_checkpoints=False)


# ---------------------------------------------------------------- the verifier agrees with the rule module


def fractions_frame(items):
    return pd.DataFrame([{
        "set": it["set"], "specimen": it["specimen"], "roi": it["roi"], "item": it["item"],
        "reference_fraction": it["reference"], "cost_fast": it["cost_fast"], "cost_slow": it["cost_slow"],
        **{f"fast_fraction_seed{s}": it["fast"][s] for s in range(6)},
        **{f"fused_fraction_seed{s}": it["fused"][s] for s in range(6)}} for it in items])


def test_verifier_recomputes_the_rule_module():
    main = main_set(**{
        SHELL_A: item(SHELL_A, 0.3125),
        "AsCast_Detail_Nital": item("AsCast_Detail_Nital", [REF, 0.375] * 3, [0.25, 0.26, 0.27, 0.30, 0.25, 0.25]),
        "Q980_0h_WC_Overview_Nital": item("Q980_0h_WC_Overview_Nital", [0.2, 0.21, 0.24, 0.3, 0.31, 0.2])})
    other = other_set(item("AsCast_Detail_Nital", [REF] * 3 + [0.375] * 3, set_name="other", item_id="4+3"))
    f = fractions_frame(main + other)
    for trio in e23.TRIOS:
        for s, items in (("main", main), ("other", other)):
            m = e23.score(e23.apply_trio(items, trio, 2.5), s)
            v = ver.measures(ver.decide(f[f["set"] == s], trio, 2.5), s)
            for k in ver.INTS:
                assert v[k] == m[k], (trio, s, k)
            for k in ver.FLOATS + ["largest_accepted_pp"]:
                assert ver.close(v[k], m[k]), (trio, s, k)
