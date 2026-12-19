"""E17 (post hoc): tables from the E17 fractions next to starter-only, E15 and E16, and the fixed verdict. CPU only.

    .venv/Scripts/python.exe -I scripts/e17_summary.py

Choices fixed before the run: logs/e17_choices_before_run.md. Inputs: results/e17_combined/{e1_roi_results.csv,
heldout.csv, other_roi_results.csv, fused_pairs.csv, diagnosis.csv} (scripts/e17_evaluate.py) and the saved
results of the other three model sets (starter-only: results/e1_seeds012, results/e3, results/other_sem,
results/e12_seed_agreement_rule; E15: results/e15_*; E16: results/e16_shells).
The E12 rule, its metrics, its tau sweep and the table readers are imported from scripts/e15_summary.py (which
imports scripts/e12_seed_agreement_rule.py), not copied.

Checks before any E17 number is read:
1. the driver, fed the starter-only inputs, reproduces the saved starter-only E12 sweep (e15_summary);
2. the same driver, fed the saved E15 and E16 fractions, reproduces their saved sweeps;
3. the two numbers the fixed reading names (2.13 pp, E15 fast BSE; 1.41 pp, E16 slow BSE) come out of the
   saved E15 and E16 rows.
Writes results/e17_combined/{tables.md, summary.md, numbers.json, sweep.csv, e12_main_fields_rows.csv,
e12_other_sem_fast_bse_rows.csv, e12_other_sem_single_step_rows.csv}.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reliable_sem.core import Dataset  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sm = _load_script("e15_summary")  # main_items, other_images, other_items, pairs_e15, evaluate_rule, ...
e12 = sm.e12

SEEDS, TAUS, NAMED, TOL = sm.SEEDS, sm.TAUS, sm.NAMED, sm.TOL
FAST, SLOW = "bse_low", "bse_high"
VIEWS, VIEW_NAME, SEM_ORDER = sm.VIEWS, sm.VIEW_NAME, sm.SEM_ORDER
VEGA3 = "VEGA3 XMH"
NO_SHELL = ("AsCast", "Q980_0h_WC")
OVERVIEWS_9H = ("Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella")
FILE_190 = 190
R = ROOT / "results"
OUT = R / "e17_combined"
SETS = ("starter", "e15", "e16", "e17")
NAME = {"starter": "starter-only", "e15": "E15", "e16": "E16", "e17": "E17"}
COLS = "starter-only / E15 / E16 / E17"
SAVED = {
    "starter": {"e1": R / "e1_seeds012/roi_results.csv", "held": R / "e3/heldout.csv",
                "other": R / "other_sem/roi_results.csv", "sweep": R / "e12_seed_agreement_rule/sweep.csv",
                "main_rows": R / "e12_seed_agreement_rule/main_fields_rows.csv",
                "other_rows": R / "e12_seed_agreement_rule/other_sem_fast_bse_rows.csv"},
    "e15": {"e1": R / "e15_e1/roi_results.csv", "held": R / "e15_e12/heldout.csv",
            "other": R / "e15_other_sem/roi_results.csv", "pairs": R / "e15_other_sem/fused_pairs.csv",
            "sweep": R / "e15_e12/sweep.csv", "main_rows": R / "e15_e12/main_fields_rows.csv",
            "other_rows": R / "e15_e12/other_sem_fast_bse_rows.csv"},
    "e16": {"e1": R / "e16_shells/e1_roi_results.csv", "held": R / "e16_shells/heldout.csv",
            "other": R / "e16_shells/other_roi_results.csv", "pairs": R / "e16_shells/fused_pairs.csv",
            "sweep": R / "e16_shells/sweep.csv", "main_rows": R / "e16_shells/e12_main_fields_rows.csv",
            "other_rows": R / "e16_shells/e12_other_sem_fast_bse_rows.csv", "diag": R / "e16_shells/diagnosis.csv"},
}
SWEEP_KEYS = ["wrong_accepts", "coverage", "mae_all_pp", "mae_accepted_pp", "raw_beam", "slow_scans", "near_misses",
              "accepted_step1", "accepted_step2", "abstained"]

# The fixed reading (logs/e17_choices_before_run.md). Not to be changed after an E17 model was evaluated.
READING = {"fast_bse_below_pp": 2.13, "fast_bse_from": "E15", "slow_bse_below_pp": 1.41, "slow_bse_from": "E16",
           "tau_pp": 2.5, "vega3_fast_bse_images": 11}


def fmt(x, f="{:.2f}") -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f.format(x)


def quad(vals, f="{:.2f}") -> str:
    return " / ".join(fmt(v, f) for v in vals)


def seeds_txt(vals) -> str:
    return "n/a" if vals is None else sm.seeds_txt(vals)


# ---------------------------------------------------------------- checks before any E17 number


def items_from(held: Path, other: Path, pairs: Path, costs: dict):
    images = sm.other_images(pd.read_csv(other))
    if len(images) != 189:
        raise SystemExit(f"{other}: expected 189 images, got {len(images)}")
    m_items = sm.main_items(pd.read_csv(held), costs)
    o_items = sm.other_items(images, sm.pairs_e15(pd.read_csv(pairs), images))
    if len(o_items) != 35 or any(it["fused"] is None for it in o_items):
        raise SystemExit(f"{pairs}: expected 35 fast BSE images, each with a slow partner")
    return m_items, o_items, images


def reproduce_saved(key: str, costs: dict) -> int:
    """The driver fed the saved E15 or E16 fractions must give their saved sweep (main and other_fast_bse)."""
    p = SAVED[key]
    res = sm.evaluate_rule(*items_from(p["held"], p["other"], p["pairs"], costs))
    saved = pd.read_csv(p["sweep"])
    n = 0
    for _, s in saved[saved.set.isin(["main", "other_fast_bse"])].iterrows():
        got = res["sweep"][(res["sweep"].set == s.set) & (res["sweep"].group == s.group) & (res["sweep"].tau_pp == s.tau_pp)]
        if len(got) != 1:
            raise SystemExit(f"{key} reproduction: no row for {s.set} {s.group} {s.tau_pp}")
        for k in SWEEP_KEYS:
            a, b = got.iloc[0][k], s[k]
            if not (np.isclose(float(a), float(b), rtol=0, atol=1e-9) if pd.notna(b) else pd.isna(a)):
                raise SystemExit(f"{key} reproduction failed: {s.set} {s.group} τ {s.tau_pp} {k}: {a} != saved {b}")
            n += 1
    return n


def mean_rows(e1: pd.DataFrame, view: str) -> float:
    x = e1[(e1.view == view) & e1.seed.isin(SEEDS)]
    if len(x) != 36 or x.roi.nunique() != 12:
        raise SystemExit(f"{view}: expected 12 fields x 3 seeds, got {len(x)} rows")
    return float(x.error_pp.mean())


def check_design_numbers(e1: dict) -> dict:
    got = {"e15_fast_bse_pp": mean_rows(e1["e15"], FAST), "e16_slow_bse_pp": mean_rows(e1["e16"], SLOW),
           "starter_fast_bse_pp": mean_rows(e1["starter"], FAST)}
    if round(got["e15_fast_bse_pp"], 2) != READING["fast_bse_below_pp"]:
        raise SystemExit(f"E15 mean fast BSE error {got['e15_fast_bse_pp']:.4f} is not the reading's 2.13")
    if round(got["e16_slow_bse_pp"], 2) != READING["slow_bse_below_pp"]:
        raise SystemExit(f"E16 mean slow BSE error {got['e16_slow_bse_pp']:.4f} is not the reading's 1.41")
    return got


# ---------------------------------------------------------------- the fixed reading


def sweep_row(sweep: pd.DataFrame, set_name: str, group: str, tau: float = NAMED) -> dict:
    r = sweep[(sweep.set == set_name) & (sweep.group == group) & (sweep.tau_pp == tau)]
    if len(r) != 1:
        raise SystemExit(f"no sweep row {set_name} {group} {tau}")
    return r.iloc[0].to_dict()


def verdict(e1_17: pd.DataFrame, sweep17: pd.DataFrame, design: dict) -> dict:
    """Better than both: mean fast BSE error (12 fields x 3 seeds) below 2.13 pp AND mean slow BSE error below
    1.41 pp AND no wrong accept on the 12 fields at tau 2.5 pp. Safe to recommend: in addition no wrong accept on
    the 11 VEGA3 fast BSE images at tau 2.5 pp. The thresholds are the numbers as written; the exact E15 and E16
    values are reported next to them in case the two readings differ."""
    fast, slow = mean_rows(e1_17, FAST), mean_rows(e1_17, SLOW)
    main, vega = sweep_row(sweep17, "main", "all"), sweep_row(sweep17, "other_fast_bse", VEGA3)
    if int(vega["n"]) != READING["vega3_fast_bse_images"] or int(main["n"]) != 12:
        raise SystemExit(f"expected 12 fields and 11 VEGA3 fast BSE images, got {main['n']} and {vega['n']}")
    c = {"fast_below": fast < READING["fast_bse_below_pp"], "slow_below": slow < READING["slow_bse_below_pp"],
         "no_wrong_12": int(main["wrong_accepts"]) == 0, "no_wrong_vega3": int(vega["wrong_accepts"]) == 0}
    exact = {"fast_below_exact_e15": fast < design["e15_fast_bse_pp"],
             "slow_below_exact_e16": slow < design["e16_slow_bse_pp"]}
    better = c["fast_below"] and c["slow_below"] and c["no_wrong_12"]
    word = ("safe to recommend" if better and c["no_wrong_vega3"] else
            "better than both, not safe to recommend" if better else "not better than both")
    return {"verdict": word, "better_than_both": better, "mean_fast_bse_pp": fast, "mean_slow_bse_pp": slow,
            "wrong_accepts_12": int(main["wrong_accepts"]), "wrong_accepts_vega3": int(vega["wrong_accepts"]),
            **c, **exact, "exact_reading_differs": (exact["fast_below_exact_e15"] != c["fast_below"]
                                                    or exact["slow_below_exact_e16"] != c["slow_below"])}


# ---------------------------------------------------------------- 1. single-view errors


def e1_section(e1: dict) -> tuple[list[str], dict]:
    md = ["## 1. Single-view error on the 12 held-out fields", "",
          "Each view alone, outer models of seeds 0, 1, 2. MAE: |predicted - reference| area fraction (pp), mean over "
          "the fields of a specimen, then over specimens (the starter's `summarize()`), as mean over seeds (min-max). "
          f"Within 5 pp: field x seed records (of 36). Mean signed and IoU: mean over the 36 records. Each cell: **{COLS}**.", "",
          "| View | MAE (pp), starter-only | MAE (pp), E15 | MAE (pp), E16 | MAE (pp), E17 | Within 5 pp | IoU | Mean signed (pp) |",
          "|---|---|---|---|---|---|---|---|"]
    nums = {}
    for v in VIEWS:
        d = {}
        for k in SETS:
            x = e1[k][e1[k].view == v]
            d[k] = {"mae": [sm.macro_mae(x[x.seed == s]) for s in SEEDS], "iou": [sm.macro_iou(x[x.seed == s]) for s in SEEDS],
                    "signed": float(x.signed_error_pp.mean()), "within5": int((x.error_pp <= TOL).sum()),
                    "mean_rows": float(x.error_pp.mean())}
        nums[v] = d
        md.append(f"| {VIEW_NAME[v]} (`{v}`) | " + " | ".join(seeds_txt(d[k]["mae"]) for k in SETS) + " | "
                  f"{quad([d[k]['within5'] for k in SETS], '{:d}')} | {quad([np.mean(d[k]['iou']) for k in SETS], '{:.3f}')} | "
                  f"{quad([d[k]['signed'] for k in SETS], '{:+.2f}')} |")
    md += ["", f"Fast BSE per field, three seeds (pp): mean signed error and mean |error|, each {COLS}; E17 seed range = "
           "max - min of the three E17 fractions.", "",
           "| Field | Mean signed error | Mean error | E17 seed range |", "|---|---|---|---|"]
    per = {}
    for roi in sorted(e1["e17"].roi.unique()):
        sg, ab = [], []
        for k in SETS:
            x = e1[k][(e1[k].view == FAST) & (e1[k].roi == roi)]
            sg.append(float(x.signed_error_pp.mean()))
            ab.append(float(x.error_pp.mean()))
        b = e1["e17"][(e1["e17"].view == FAST) & (e1["e17"].roi == roi)]
        rng = 100 * float(b.predicted_fraction.max() - b.predicted_fraction.min())
        per[roi] = {"signed": dict(zip(SETS, sg)), "abs": dict(zip(SETS, ab)), "e17_seed_range_pp": rng}
        md.append(f"| {roi} | {quad(sg, '{:+.2f}')} | {quad(ab)} | {rng:.2f} |")
    nums["fast_bse_per_field"] = per
    return md, nums


# ---------------------------------------------------------------- 2. E12 on the 12 fields


def sweep_table(sweeps: dict, set_name: str, group: str) -> list[str]:
    md = ["| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | "
          "Slow scans | Near misses (3-5 pp) |", "|---|---|---|---|---|---|---|---|"]
    rows = {k: sweeps[k][(sweeps[k].set == set_name) & (sweeps[k].group == group)].set_index("tau_pp") for k in SETS}

    def cell(t, key, f):
        return quad([None if pd.isna(rows[k].loc[t, key]) else float(rows[k].loc[t, key]) for k in SETS], f)
    for t in TAUS:
        tt = f"**{t:.1f}**" if t == NAMED else f"{t:.1f}"
        md.append(f"| {tt} | {cell(t, 'wrong_accepts', '{:.0f}')} | {cell(t, 'coverage', '{:.2f}')} | "
                  f"{cell(t, 'mae_all_pp', '{:.2f}')} | {cell(t, 'mae_accepted_pp', '{:.2f}')} | "
                  f"{cell(t, 'raw_beam', '{:.2f}')} | {cell(t, 'slow_scans', '{:.0f}')} | {cell(t, 'near_misses', '{:.0f}')} |")
    return md


def bool_col(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].astype(str).str.lower().isin(["true", "1"])


def named_rows(rows: pd.DataFrame, tau: float, kind: str) -> list[str]:
    """kind 'wrong': accepted and > 5 pp off; 'near': accepted and 3-5 pp off."""
    r = rows[np.isclose(rows.tau_pp.astype(float), tau)]
    acc = bool_col(r, "accepted")
    e = r.error_pp.astype(float)
    sel = r[acc & (e > TOL)] if kind == "wrong" else r[acc & (e > e12.NEAR_MISS_LOW_PP) & (e <= TOL)]
    out = []
    for x in sel.itertuples():
        where = "fast" if int(x.stage) == 1 else "after slow"
        label = x.roi if x.set == "main" else f"files {x.item} {x.sem} {x.roi}"
        out.append(f"{label} {float(x.signed_error_pp):+.2f} pp ({where})")
    return out


def largest_accepted(rows: pd.DataFrame, tau: float = NAMED) -> float | None:
    r = rows[np.isclose(rows.tau_pp.astype(float), tau) & bool_col(rows, "accepted")]
    return None if r.empty else float(r.error_pp.astype(float).max())


def e12_main_section(main_rows: dict, sweeps: dict) -> tuple[list[str], dict]:
    md = ["## 2. The E12 rule on the 12 held-out fields", "",
          "Same rule and τ sweep as E12 (`results/e12_seed_agreement_rule/summary.md`), imported, not copied. "
          f"τ = {NAMED} pp is the named value. Each cell: **{COLS}**.", "",
          *sweep_table(sweeps, "main", "all"), "",
          f"Per field at τ = {NAMED} pp ({COLS}):", "",
          "| Field | Fast range (pp) | Decision | Final signed error (pp) |", "|---|---|---|---|"]
    at = {k: main_rows[k][np.isclose(main_rows[k].tau_pp.astype(float), NAMED)].set_index("roi") for k in SETS}
    for roi in sorted(at["e17"].index):
        md.append(f"| {roi} | {quad([float(at[k].loc[roi, 'fast_range_pp']) for k in SETS])} | "
                  f"{' / '.join(str(at[k].loc[roi, 'decision']) for k in SETS)} | "
                  f"{quad([float(at[k].loc[roi, 'signed_error_pp']) for k in SETS], '{:+.2f}')} |")
    nums = {"largest_accepted_error_pp": {k: largest_accepted(main_rows[k]) for k in SETS},
            "wrong_accepts_named": {k: {str(t): named_rows(main_rows[k], t, "wrong") for t in TAUS} for k in SETS},
            "near_misses_named": {k: named_rows(main_rows[k], NAMED, "near") for k in SETS}}
    md += ["", f"Largest accepted error at τ = {NAMED} pp ({COLS}): "
           f"{quad([nums['largest_accepted_error_pp'][k] for k in SETS])} pp.", "",
           "Wrong accepts on the 12 fields, every set and every τ:"]
    for k in SETS:
        w = nums["wrong_accepts_named"][k]
        md.append(f"- {NAME[k]}: " + ("; ".join(f"τ = {t}: {', '.join(v)}" for t, v in w.items() if v) or "none at any τ"))
    md += ["", f"Near misses (accepted, 3-5 pp off) at τ = {NAMED} pp:"]
    for k in SETS:
        md.append(f"- {NAME[k]}: " + ("; ".join(nums["near_misses_named"][k]) or "none"))
    return md, nums


# ---------------------------------------------------------------- 3. other microscopes


def other_section(other: dict, other_rows: dict, sweeps: dict) -> tuple[list[str], dict]:
    def per_seed(df):
        return [float(df[df.seed == s].groupby("specimen").error_pp.mean().mean()) for s in SEEDS]

    md = ["## 3. Other microscopes (189 images)", "",
          "Each image predicted only by the three outer models of the fold that held its specimen out; inference as "
          "`scripts/other_sem_eval.py`. MAE per seed: mean over the regions of a specimen, then over specimens; shown as "
          f"mean over seeds (min-max). Within 5 pp: image x seed records. Each cell: **{COLS}**. PFIB and Zeiss were seen "
          "in training by E15 and E17 (images of the training specimens only), never by starter-only or E16. VEGA3 was "
          "seen by no model set.", "",
          "| SEM | Detector | Dwell | Images | MAE (pp), starter-only | MAE (pp), E15 | MAE (pp), E16 | MAE (pp), E17 | Within 5 pp |",
          "|---|---|---|---|---|---|---|---|---|"]
    nums = {}

    def add(label, fn):
        d = {k: other[k][fn(other[k])] for k in SETS}
        ps = {k: per_seed(d[k]) for k in SETS}
        w = " / ".join(f"{int((d[k].error_pp <= TOL).sum())}/{len(d[k])}" for k in SETS)
        md.append(f"| {label} | {d['e17'].file_id.nunique()} | " + " | ".join(seeds_txt(ps[k]) for k in SETS) + f" | {w} |")
        return ps

    for sem in SEM_ORDER:
        for det in ("BSE", "SE", "InLens"):
            for cat in ("low", "high"):
                fn = (lambda s, d_, c: lambda df: (df["sem"] == s) & (df.detector == d_) & (df.dwell_cat == c))(sem, det, cat)
                if other["e17"][fn(other["e17"])].empty:
                    continue
                nums[f"{sem} {det} {cat}"] = add(f"{sem} | {det} | {'fast' if cat == 'low' else 'slow'}", fn)
    groups = {"fast BSE, all instruments": lambda d: (d.detector == "BSE") & (d.dwell_cat == "low"),
              **{f"fast BSE, {s}": (lambda s_: lambda d: (d["sem"] == s_) & (d.detector == "BSE") & (d.dwell_cat == "low"))(s)
                 for s in SEM_ORDER},
              "all 189": lambda d: d.file_id > -1}
    md += ["", "| Group | Images | MAE (pp), starter-only | MAE (pp), E15 | MAE (pp), E16 | MAE (pp), E17 | Within 5 pp |",
           "|---|---|---|---|---|---|---|"]
    for g, fn in groups.items():
        nums[g] = add(g, fn)
    md += ["", f"E12 two-step rule on the 35 fast BSE images (plain mean over images, as E12). Each cell: **{COLS}**.", "",
           "All 35:", "", *sweep_table(sweeps, "other_fast_bse", "all")]
    for sem in SEM_ORDER:
        n = int(sweeps["e17"][(sweeps["e17"].set == "other_fast_bse") & (sweeps["e17"].group == sem)].n.iloc[0])
        md += ["", f"{sem} ({n} images):", "", *sweep_table(sweeps, "other_fast_bse", sem)]
    nums["wrong_accepts_named"] = {k: {str(t): named_rows(other_rows[k], t, "wrong") for t in TAUS} for k in SETS}
    nums["largest_accepted_error_pp"] = {k: largest_accepted(other_rows[k]) for k in SETS}
    md += ["", f"Wrong accepts on the 35 fast BSE images, by name, at τ = {NAMED} pp:"]
    for k in SETS:
        md.append(f"- {NAME[k]}: " + ("; ".join(nums["wrong_accepts_named"][k][str(NAMED)]) or "none"))
    md += ["", "E17 wrong accepts on the fast BSE images, every τ:"]
    for t in TAUS:
        md.append(f"- τ = {t:.1f}: " + ("; ".join(nums["wrong_accepts_named"]["e17"][str(t)]) or "none"))
    md += ["", f"Largest accepted error at τ = {NAMED} pp ({COLS}): "
           f"{quad([nums['largest_accepted_error_pp'][k] for k in SETS])} pp."]
    return md, nums


def file190_section(other_rows: dict) -> tuple[list[str], dict]:
    md = [f"## 4. File {FILE_190} (VEGA3, fast BSE), by name", "",
          "E16 accepted this image at the fast scan 80.6 pp off; the starter-only rule refused it. Fractions of the "
          "three trainings of the fold, the E12 decision at each τ, and the final error.", "",
          "| Model set | Field | Fast fractions, seeds 0 / 1 / 2 (%) | Fast range (pp) | Label (%) | "
          f"Decision at τ = {NAMED} pp | Final signed error (pp) | Accepted at τ (pp) |", "|---|---|---|---|---|---|---|---|"]
    nums = {}
    for k in SETS:
        r = other_rows[k]
        r = r[r["item"].astype(str).str.split("+").str[0] == str(FILE_190)]
        if r.empty:
            raise SystemExit(f"{NAME[k]}: no row for file {FILE_190}")
        x = r[np.isclose(r.tau_pp.astype(float), NAMED)].iloc[0]
        acc_taus = [float(t) for t, a in zip(r.tau_pp, bool_col(r, "accepted")) if a]
        fr = [100 * float(x[f"fast_fraction_seed{s}"]) for s in SEEDS]
        nums[k] = {"item": str(x["item"]), "sem": x["sem"], "roi": x["roi"], "fast_pct": fr,
                   "fast_range_pp": float(x.fast_range_pp), "label_pct": 100 * float(x.reference_fraction),
                   "decision": x.decision, "signed_error_pp": float(x.signed_error_pp), "accepted_taus": acc_taus}
        md.append(f"| {NAME[k]} | {x['roi']} ({x['item']}) | {' / '.join(f'{v:.1f}' for v in fr)} | {float(x.fast_range_pp):.2f} | "
                  f"{100 * float(x.reference_fraction):.1f} | {x.decision} | {float(x.signed_error_pp):+.2f} | "
                  f"{', '.join(f'{t:.1f}' for t in acc_taus) or 'none'} |")
    return md, nums


# ---------------------------------------------------------------- 5 and 6: diagnosis, harm check


def diagnosis_section(diag17: pd.DataFrame, diag16: pd.DataFrame) -> tuple[list[str], dict]:
    md = ["## 5. Diagnosis on the two Q980_9h_AC Overviews", "",
          "As E16 (pilot `shell.py`): the labelled carbide is split into light and dark by a two-component Gaussian "
          "mixture on the smoothed slow BSE image; interior = label eroded by a 9 x 9 ellipse. Missed = share of that "
          "interior the fast BSE maps (three seeds averaged) do not call carbide. Errors: three-seed mean signed (pp). "
          f"Each cell: **{COLS}** (E15 maps were not kept: n/a).", "",
          "| Overview | Light interior missed, fast (%) | Dark interior missed, fast (%) | Light interior missed, slow (%) | "
          "Fast BSE error (pp) | Slow BSE error (pp) |", "|---|---|---|---|---|---|"]
    a = diag17.set_index(["model", "roi"])
    b = diag16.set_index(["model", "roi"])
    nums = {}
    for roi in OVERVIEWS_9H:
        rows = {"starter": a.loc[("starter-only", roi)], "e15": None, "e16": b.loc[("E16", roi)], "e17": a.loc[("E17", roi)]}
        if not np.isclose(float(rows["starter"].miss_light), float(b.loc[("starter-only", roi)].miss_light)):
            raise SystemExit(f"{roi}: starter-only diagnosis differs between the E16 and E17 runs")
        g = lambda key: [None if rows[k] is None else float(rows[k][key]) for k in SETS]  # noqa: E731
        nums[roi] = {key: dict(zip(SETS, g(key))) for key in ("miss_light", "miss_dark", "miss_light_slow", "err_fast", "err_slow")}
        md.append(f"| {roi} | {quad(g('miss_light'), '{:.1f}')} | {quad(g('miss_dark'), '{:.1f}')} | "
                  f"{quad(g('miss_light_slow'), '{:.1f}')} | {quad(g('err_fast'), '{:+.2f}')} | {quad(g('err_slow'), '{:+.2f}')} |")
    return md, nums


def harm_section(e1: dict) -> tuple[list[str], dict]:
    md = ["## 6. Harm check on AsCast and Q980_0h_WC (no shell seen)", "",
          "Signed error, mean over seeds 0-2 (pp); positive = more carbide called than labelled, which painted shells "
          f"could cause near carbides. Each cell: **{COLS}**.", "", "| Field | Fast BSE | Slow BSE |", "|---|---|---|"]
    nums = {}

    def m(df, view, sel):
        return float(df[(df.view == view) & sel(df)].signed_error_pp.mean())
    for roi in sorted(r for r in e1["e17"].roi.unique() if r.rsplit("_", 2)[0] in NO_SHELL):
        sel = lambda df, r=roi: df.roi == r  # noqa: E731
        vals = {v: [m(e1[k], v, sel) for k in SETS] for v in (FAST, SLOW)}
        nums[roi] = vals
        md.append(f"| {roi} | {quad(vals[FAST], '{:+.2f}')} | {quad(vals[SLOW], '{:+.2f}')} |")
    for sp in NO_SHELL:
        sel = lambda df, s=sp: df.specimen == s  # noqa: E731
        vals = {v: [m(e1[k], v, sel) for k in SETS] for v in (FAST, SLOW)}
        nums[sp] = vals
        md.append(f"| **{sp}, 4 fields** | {quad(vals[FAST], '{:+.2f}')} | {quad(vals[SLOW], '{:+.2f}')} |")
    return md, nums


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=str(OUT), help="E17 inputs and outputs (only results/e17_combined)")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    if d.resolve() != OUT.resolve():
        raise SystemExit(f"refusing {d}: E17 writes only to {OUT}")
    inputs = {k: d / f for k, f in (("e1", "e1_roi_results.csv"), ("held", "heldout.csv"), ("other", "other_roi_results.csv"),
                                     ("pairs", "fused_pairs.csv"), ("diag", "diagnosis.csv"))}
    for p in inputs.values():
        if not p.exists():
            raise SystemExit(f"missing {p}: run scripts/e17_evaluate.py first")

    # Checks before any E17 number is read.
    costs = e12.region_costs(Dataset(ROOT / "data/processed"))
    n_starter = sm.reproduce_starter(costs)
    print(f"check passed: the driver reproduces {n_starter} saved starter-only E12 sweep numbers", flush=True)
    n_saved = {k: reproduce_saved(k, costs) for k in ("e15", "e16")}
    print(f"check passed: the driver reproduces the saved E15 ({n_saved['e15']}) and E16 ({n_saved['e16']}) sweep numbers",
          flush=True)
    e1 = {k: pd.read_csv(SAVED[k]["e1"]) for k in ("starter", "e15", "e16")}
    e1["starter"] = e1["starter"].query("seed in @SEEDS")
    design = check_design_numbers(e1)
    print(f"check passed: E15 fast BSE {design['e15_fast_bse_pp']:.4f} pp and E16 slow BSE {design['e16_slow_bse_pp']:.4f} pp "
          "match the reading's 2.13 and 1.41", flush=True)

    # E17 numbers.
    e1["e17"] = pd.read_csv(inputs["e1"])
    m_items, o_items, images = items_from(inputs["held"], inputs["other"], inputs["pairs"], costs)
    res = sm.evaluate_rule(m_items, o_items, images)
    e12.write_csv(d / "e12_main_fields_rows.csv", res["main_rows"], e12.ROW_FIELDS)
    e12.write_csv(d / "e12_other_sem_fast_bse_rows.csv", res["other_rows"], e12.ROW_FIELDS)
    e12.write_csv(d / "e12_other_sem_single_step_rows.csv", res["single"])
    res["sweep"].to_csv(d / "sweep.csv", index=False)
    sweeps = {k: pd.read_csv(SAVED[k]["sweep"]) for k in ("starter", "e15", "e16")}
    sweeps["e17"] = pd.read_csv(d / "sweep.csv")
    main_rows = {k: pd.read_csv(SAVED[k]["main_rows"]) for k in ("starter", "e15", "e16")}
    main_rows["e17"] = pd.read_csv(d / "e12_main_fields_rows.csv")
    other_rows = {k: pd.read_csv(SAVED[k]["other_rows"]) for k in ("starter", "e15", "e16")}
    other_rows["e17"] = pd.read_csv(d / "e12_other_sem_fast_bse_rows.csv")
    other = {k: pd.read_csv(SAVED[k]["other"]) for k in ("starter", "e15", "e16")}
    other["e17"] = pd.read_csv(inputs["other"])

    v = verdict(e1["e17"], sweeps["e17"], design)
    md1, n1 = e1_section(e1)
    md2, n2 = e12_main_section(main_rows, sweeps)
    md3, n3 = other_section(other, other_rows, sweeps)
    md4, n4 = file190_section(other_rows)
    md5, n5 = diagnosis_section(pd.read_csv(inputs["diag"]), pd.read_csv(SAVED["e16"]["diag"]))
    md6, n6 = harm_section(e1)
    at_named = {name: {k: sweep_row(sweeps[k], s, g) for k in SETS}
                for name, s, g in (("main", "main", "all"), ("other_all", "other_fast_bse", "all"),
                                   ("other_vega3", "other_fast_bse", VEGA3))}
    numbers = {"verdict": v, "reading": READING, "design_numbers": design, "e1": n1, "e12_main": n2, "other": n3,
               "file_190": n4, "diagnosis": n5, "harm": n6, "e12_at_named_tau": at_named,
               "reproduced": {"starter": n_starter, **n_saved}}
    (d / "numbers.json").write_text(json.dumps(numbers, indent=2, default=float) + "\n", encoding="utf-8")

    stamp = f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by `scripts/e17_summary.py`."
    head = ["# E17 (post hoc): extra images and painted shells together", "",
            "> Post hoc on all 12 fields and all other-microscope images (E15 and E16 had been seen): a description, "
            "not a test. The starter-only models stay the headline. Choices fixed before any E17 number: "
            "`logs/e17_choices_before_run.md`.", "",
            f"Checks before any E17 number was read: the E12 driver reproduced all {n_starter} saved starter-only E12 "
            f"sweep numbers, and the saved E15 ({n_saved['e15']}) and E16 ({n_saved['e16']}) sweep numbers from their "
            f"saved fractions; the two numbers the reading names come out of the saved rows (E15 fast BSE "
            f"{design['e15_fast_bse_pp']:.4f} pp, E16 slow BSE {design['e16_slow_bse_pp']:.4f} pp). The evaluation code "
            "reproduced a starter-only model's fractions first (`starter_check.md`)."]
    tables = head + ["", *md1, "", *md2, "", *md3, "", *md4, "", *md5, "", *md6, "", "---", stamp]
    (d / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")

    e1f, e1s = n1[FAST], n1[SLOW]
    mm, mo, mv = at_named["main"], at_named["other_all"], at_named["other_vega3"]
    yes = lambda b: "yes" if b else "no"  # noqa: E731
    summary = head + [
        "", f"## Verdict (fixed reading): **{v['verdict']}**", "",
        "| Condition | Reading | E17 | Holds |", "|---|---|---|---|",
        f"| Mean fast BSE error, 12 fields x 3 seeds | below 2.13 pp (E15) | {v['mean_fast_bse_pp']:.2f} pp | {yes(v['fast_below'])} |",
        f"| Mean slow BSE error, 12 fields x 3 seeds | below 1.41 pp (E16) | {v['mean_slow_bse_pp']:.2f} pp | {yes(v['slow_below'])} |",
        f"| Wrong accepts, 12 fields, τ = 2.5 pp | 0 | {v['wrong_accepts_12']}/12 | {yes(v['no_wrong_12'])} |",
        f"| Wrong accepts, 11 VEGA3 fast BSE images, τ = 2.5 pp (for \"safe to recommend\") | 0 | "
        f"{v['wrong_accepts_vega3']}/11 | {yes(v['no_wrong_vega3'])} |",
        "", "\"Better than both\" = the first three; \"safe to recommend\" = all four. Thresholds as written in the reading"
        + (f"; against the exact E15 and E16 values ({design['e15_fast_bse_pp']:.4f}, {design['e16_slow_bse_pp']:.4f} pp) "
           "the outcome would differ." if v["exact_reading_differs"] else
           f"; the exact E15 and E16 values ({design['e15_fast_bse_pp']:.4f}, {design['e16_slow_bse_pp']:.4f} pp) give the same outcome."),
        "", f"## Headline numbers ({COLS})", "", "| Quantity | Value |", "|---|---|",
        f"| Fast BSE MAE, 12 fields, mean of 3 trainings (pp) | {quad([np.mean(e1f[k]['mae']) for k in SETS])} |",
        f"| Slow BSE MAE (pp) | {quad([np.mean(e1s[k]['mae']) for k in SETS])} |",
        *[f"| {roi}, fast BSE, three-seed mean signed error (pp) | {quad([n1['fast_bse_per_field'][roi]['signed'][k] for k in SETS], '{:+.2f}')} |"
          for roi in OVERVIEWS_9H],
        f"| E12 τ = 2.5 pp, 12 fields: wrong accepts | {quad([mm[k]['wrong_accepts'] for k in SETS], '{:.0f}')} |",
        f"| E12 τ = 2.5 pp, 12 fields: accepted | {quad([mm[k]['n_accepted'] for k in SETS], '{:.0f}')} (of 12) |",
        f"| E12 τ = 2.5 pp, 12 fields: error, all fields (pp) | {quad([mm[k]['mae_all_pp'] for k in SETS])} |",
        f"| E12 τ = 2.5 pp, 12 fields: beam (x fast) | {quad([mm[k]['raw_beam'] for k in SETS])} |",
        f"| E12 τ = 2.5 pp, 12 fields: slow scans | {quad([mm[k]['slow_scans'] for k in SETS], '{:.0f}')} |",
        f"| E12 τ = 2.5 pp, 12 fields: largest accepted error (pp) | {quad([n2['largest_accepted_error_pp'][k] for k in SETS])} |",
        f"| E12 τ = 2.5 pp, 35 other-microscope fast BSE: wrong accepts | {quad([mo[k]['wrong_accepts'] for k in SETS], '{:.0f}')} |",
        f"| E12 τ = 2.5 pp, 35 other-microscope: accepted | {quad([mo[k]['n_accepted'] for k in SETS], '{:.0f}')} (of 35) |",
        f"| E12 τ = 2.5 pp, 35 other-microscope: error, all (pp) | {quad([mo[k]['mae_all_pp'] for k in SETS])} |",
        f"| E12 τ = 2.5 pp, 35 other-microscope: beam (x fast) | {quad([mo[k]['raw_beam'] for k in SETS])} |",
        f"| E12 τ = 2.5 pp, 11 VEGA3: wrong accepts | {quad([mv[k]['wrong_accepts'] for k in SETS], '{:.0f}')} |",
        f"| E12 τ = 2.5 pp, 11 VEGA3: accepted | {quad([mv[k]['n_accepted'] for k in SETS], '{:.0f}')} (of 11) |",
        f"| E12 τ = 2.5 pp, 11 VEGA3: error, all (pp) | {quad([mv[k]['mae_all_pp'] for k in SETS])} |",
        f"| File 190 (VEGA3, Q980_9h_AC_Detail_Vilella): decision at τ = 2.5 pp | {' / '.join(n4[k]['decision'] for k in SETS)} |",
        f"| File 190: final signed error (pp) | {quad([n4[k]['signed_error_pp'] for k in SETS], '{:+.2f}')} |",
        *[f"| {roi}: light interior missed on the fast scan (%) | {quad([n5[roi]['miss_light'][k] for k in SETS], '{:.1f}')} |"
          for roi in OVERVIEWS_9H],
        "", f"Every wrong accept at τ = {NAMED} pp, by name:"]
    for k in SETS:
        w12 = n2["wrong_accepts_named"][k][str(NAMED)]
        wo = n3["wrong_accepts_named"][k][str(NAMED)]
        summary.append(f"- {NAME[k]}: 12 fields: {'; '.join(w12) or 'none'}. Other microscopes: {'; '.join(wo) or 'none'}.")
    summary += ["", "Full tables (single views, τ sweeps, instruments, file 190, diagnosis, harm check): `tables.md`. "
                "Independent recomputation: `check.md` (`scripts/e17_check.py`). Training log: `logs/e17_training_log.csv`.",
                "", "---", stamp]
    (d / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
