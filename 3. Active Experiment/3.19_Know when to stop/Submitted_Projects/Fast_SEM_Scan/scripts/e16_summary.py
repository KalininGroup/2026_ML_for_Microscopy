"""E16 (post hoc): tables from the E16 fractions next to the starter-only numbers, and the fixed verdict.
Nothing runs on a GPU.

    .venv/Scripts/python.exe -I scripts/e16_summary.py

Choices fixed before the run: logs/e16_choices_before_run.md. Inputs: results/e16_shells/{e1_roi_results.csv,
heldout.csv, other_roi_results.csv, fused_pairs.csv, diagnosis.csv} (scripts/e16_evaluate.py), the
starter-only results (results/e1_seeds012, results/e3/heldout.csv, results/other_sem,
results/e12_seed_agreement_rule) and, as a third column where the same number exists, E15 (results/e15_*:
a different change, trained with extra images from other microscopes).
The E12 rule, its metrics, its tau sweep and the table readers are imported from scripts/e15_summary.py and
scripts/e12_seed_agreement_rule.py, not copied. First check: the same driver, fed the starter-only inputs,
must reproduce the saved starter-only E12 sweep. Then the starter-only numbers named in the design must come
out of the saved results. Only then are E16 numbers read.
Writes results/e16_shells/{tables.md, summary.md, numbers.json, sweep.csv, e12_main_fields_rows.csv,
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


sm = _load_script("e15_summary")  # E12 driver: main_items, other_images, other_items, pairs_e15, evaluate_rule ...
e12 = sm.e12

SEEDS = sm.SEEDS
TAUS, NAMED, TOL = sm.TAUS, sm.NAMED, sm.TOL
FAST, SLOW = "bse_low", "bse_high"
VIEWS, VIEW_NAME, SEM_ORDER = sm.VIEWS, sm.VIEW_NAME, sm.SEM_ORDER
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
NO_SHELL = ("AsCast", "Q980_0h_WC")
R = ROOT / "results"
OUT = R / "e16_shells"
E1_STARTER, HELD_STARTER, OTHER_STARTER = R / "e1_seeds012/roi_results.csv", R / "e3/heldout.csv", R / "other_sem/roi_results.csv"
E12_DIR = R / "e12_seed_agreement_rule"
E15 = {"e1": R / "e15_e1/roi_results.csv", "sweep": R / "e15_e12/sweep.csv",
       "main_rows": R / "e15_e12/main_fields_rows.csv", "other": R / "e15_other_sem/roi_results.csv"}
E15_NOTE = ("E15 is shown only as a third column for reference: a different change (trained with extra PFIB and "
            "Zeiss images of the training specimens), not part of E16.")

# The fixed reading (logs/e16_choices_before_run.md). Not to be changed after an E16 model was evaluated.
READING = {
    "mean_fast_bse_below_pp": 3.09,
    "overview_from_pp": {"Q980_9h_AC_Overview_Nital": -4.69, "Q980_9h_AC_Overview_Vilella": -4.00},
    "other_field_worse_by_more_than_pp": 2.0,
}


def f2(x) -> str:
    return sm.f2(x)


def triple(a, b, c, fmt="{:.2f}") -> str:
    def one(x):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)
    return f"{one(a)} / {one(b)} / {one(c)}"


# ---------------------------------------------------------------- the fixed reading


def check_design_numbers(starter_e1: pd.DataFrame) -> dict:
    """The starter-only numbers the design names must come out of the saved starter-only rows."""
    f = starter_e1[starter_e1.view == FAST]
    if len(f) != 36:
        raise SystemExit(f"starter-only fast BSE rows: {len(f)}, expected 36")
    got = {"mean_fast_bse_pp": float(f.error_pp.mean()),
           "overview_pp": {roi: float(f[f.roi == roi].signed_error_pp.mean()) for roi in READING["overview_from_pp"]}}
    if round(got["mean_fast_bse_pp"], 2) != READING["mean_fast_bse_below_pp"]:
        raise SystemExit(f"starter-only mean fast BSE error {got['mean_fast_bse_pp']:.4f} is not the design's 3.09")
    for roi, v in got["overview_pp"].items():
        if round(v, 2) != READING["overview_from_pp"][roi]:
            raise SystemExit(f"starter-only {roi} {v:.4f} is not the design's {READING['overview_from_pp'][roi]}")
    return got


def verdict(e16_e1: pd.DataFrame, starter_e1: pd.DataFrame) -> dict:
    """Helped: mean fast BSE error over the 12 fields (3 seeds) below 3.09 pp, AND both Q980_9h_AC Overviews
    closer to the label than -4.69 / -4.00 pp (three-seed mean signed error), AND no other field's three-seed
    mean error (mean of |error| over seeds) worse than starter-only by more than 2 pp.
    Did not help: neither of the first two holds. Mixed: anything else."""
    f16, f0 = e16_e1[e16_e1.view == FAST], starter_e1[starter_e1.view == FAST]
    if len(f16) != 36 or sorted(f16.seed.unique()) != list(SEEDS) or f16.roi.nunique() != 12:
        raise SystemExit("E16 fast BSE rows: expected 12 fields x 3 seeds")
    mean16 = float(f16.error_pp.mean())
    ov = {roi: float(f16[f16.roi == roi].signed_error_pp.mean()) for roi in READING["overview_from_pp"]}
    m16, m0 = f16.groupby("roi").error_pp.mean(), f0.groupby("roi").error_pp.mean()
    others = [r for r in m16.index if r not in READING["overview_from_pp"]]
    worse = {r: float(m16[r] - m0[r]) for r in others}
    c1 = mean16 < READING["mean_fast_bse_below_pp"]
    c2 = all(abs(ov[r]) < abs(v) for r, v in READING["overview_from_pp"].items())
    c3 = all(w <= READING["other_field_worse_by_more_than_pp"] for w in worse.values())
    word = "helped" if (c1 and c2 and c3) else ("did not help" if not (c1 or c2) else "mixed")
    return {"verdict": word, "mean_fast_bse_pp": mean16, "mean_below_3.09": c1, "overview_pp": ov,
            "overviews_closer": c2, "other_fields_worse_pp": worse, "largest_worsening_pp": max(worse.values()),
            "largest_worsening_field": max(worse, key=worse.get), "no_field_worse_by_more_than_2": c3}


# ---------------------------------------------------------------- item 1: single-view errors


def e1_section(e16: pd.DataFrame, starter: pd.DataFrame, e15: pd.DataFrame | None) -> tuple[list[str], dict]:
    md = ["## 1. Single-view error on the 12 held-out fields", "",
          "Each view alone, outer models of seeds 0, 1, 2. MAE: |predicted - reference| area fraction (pp), mean over "
          "the fields of a specimen, then over specimens (the starter's `summarize()`), as mean over seeds (min-max). "
          "Within 5 pp: field x seed records (of 36). Each cell: **starter-only / E16 / E15**.", "",
          "| View | MAE (pp), starter-only | MAE (pp), E16 | MAE (pp), E15 | Within 5 pp | IoU | Mean signed (pp) |",
          "|---|---|---|---|---|---|---|"]
    nums = {}
    sets = {"starter": starter, "e16": e16, "e15": e15}
    for v in VIEWS:
        d = {}
        for k, df in sets.items():
            if df is None:
                d[k] = None
                continue
            x = df[df.view == v]
            d[k] = {"mae": [sm.macro_mae(x[x.seed == s]) for s in SEEDS],
                    "iou": [sm.macro_iou(x[x.seed == s]) for s in SEEDS],
                    "signed": float(x.signed_error_pp.mean()), "within5": int((x.error_pp <= TOL).sum())}
        nums[v] = d

        def g(k, key, fn=lambda z: z):
            return None if d[k] is None else fn(d[k][key])
        md.append(f"| {VIEW_NAME[v]} (`{v}`) | {sm.seeds_txt(d['starter']['mae'])} | {sm.seeds_txt(d['e16']['mae'])} | "
                  f"{'n/a' if d['e15'] is None else sm.seeds_txt(d['e15']['mae'])} | "
                  f"{triple(g('starter', 'within5'), g('e16', 'within5'), g('e15', 'within5'), '{:d}/36')} | "
                  f"{triple(g('starter', 'iou', np.mean), g('e16', 'iou', np.mean), g('e15', 'iou', np.mean), '{:.3f}')} | "
                  f"{triple(g('starter', 'signed'), g('e16', 'signed'), g('e15', 'signed'), '{:+.2f}')} |")
    md += ["", "Fast BSE per field, three seeds (pp). Mean signed error and mean |error|, each starter-only / E16 / E15; "
           "E16 seed range = max - min of the three E16 fractions.", "",
           "| Field | Mean signed error | Mean error | E16 seed range |", "|---|---|---|---|"]
    per_field = {}
    for roi in sorted(e16.roi.unique()):
        row = {}
        for k, df in sets.items():
            x = None if df is None else df[(df.view == FAST) & (df.roi == roi)]
            row[k] = None if x is None else (float(x.signed_error_pp.mean()), float(x.error_pp.mean()))
        b = e16[(e16.view == FAST) & (e16.roi == roi)]
        rng = 100 * float(b.predicted_fraction.max() - b.predicted_fraction.min())
        per_field[roi] = {**{k: v for k, v in row.items()}, "e16_seed_range_pp": rng}
        sg = [None if row[k] is None else row[k][0] for k in sets]
        ab = [None if row[k] is None else row[k][1] for k in sets]
        md.append(f"| {roi} | {triple(*sg, '{:+.2f}')} | {triple(*ab)} | {rng:.2f} |")
    nums["fast_bse_per_field"] = per_field
    return md, nums


# ---------------------------------------------------------------- item 2 and the E12 part of item 3


def side_by_side3(sweeps: dict, set_name: str, group: str) -> list[str]:
    md = ["| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | "
          "Slow scans | Near misses (3-5 pp) |", "|---|---|---|---|---|---|---|---|"]
    rows = {}
    for k, df in sweeps.items():
        sel = None if df is None else df[(df.set == set_name) & (df.group == group)].set_index("tau_pp")
        rows[k] = None if sel is None or sel.empty else sel

    def cell(t, key, fmt):
        vals = [None if rows[k] is None else rows[k].loc[t, key] for k in ("starter", "e16", "e15")]
        vals = [None if v is None or pd.isna(v) else float(v) for v in vals]
        return triple(*vals, fmt)
    for t in TAUS:
        tt = f"**{t:.1f}**" if t == NAMED else f"{t:.1f}"
        md.append(f"| {tt} | {cell(t, 'wrong_accepts', '{:.0f}')} | {cell(t, 'coverage', '{:.2f}')} | "
                  f"{cell(t, 'mae_all_pp', '{:.2f}')} | {cell(t, 'mae_accepted_pp', '{:.2f}')} | "
                  f"{cell(t, 'raw_beam', '{:.2f}')} | {cell(t, 'slow_scans', '{:.0f}')} | {cell(t, 'near_misses', '{:.0f}')} |")
    return md


def e12_main_section(res: dict, sweeps: dict, e15_rows: pd.DataFrame | None) -> list[str]:
    starter_rows = pd.read_csv(E12_DIR / "main_fields_rows.csv").query("tau_pp == @NAMED").set_index("roi")
    e15n = None if e15_rows is None else e15_rows.query("tau_pp == @NAMED").set_index("roi")
    md = ["## 2. The E12 rule on the 12 held-out fields", "",
          "Same rule and τ sweep as E12 (`results/e12_seed_agreement_rule/summary.md`), imported, not copied. "
          f"τ = {NAMED} pp is the named value. Each cell: **starter-only / E16 / E15**.", "",
          *side_by_side3(sweeps, "main", "all"), "",
          f"Per field at τ = {NAMED} pp (starter-only / E16 / E15):", "",
          "| Field | Fast range (pp) | Decision | Final signed error (pp) |", "|---|---|---|---|"]
    for r in [r for r in res["main_rows"] if r["tau_pp"] == NAMED]:
        s = starter_rows.loc[r["roi"]]
        c = None if e15n is None else e15n.loc[r["roi"]]
        md.append(f"| {r['roi']} | {triple(s.fast_range_pp, r['fast_range_pp'], None if c is None else c.fast_range_pp)} | "
                  f"{s.decision} / {r['decision']} / {'n/a' if c is None else c.decision} | "
                  f"{triple(s.signed_error_pp, r['signed_error_pp'], None if c is None else c.signed_error_pp, '{:+.2f}')} |")
    md += ["", "E16 near misses (accepted, 3-5 pp off):"]
    for t in TAUS:
        near = [r for r in res["main_rows"] if r["tau_pp"] == t and r["accepted"] and e12.NEAR_MISS_LOW_PP < r["error_pp"] <= TOL]
        md.append(f"- τ = {t:.1f}: " + ("; ".join(f"{r['roi']} {r['signed_error_pp']:+.2f} pp "
                                                  f"({'fast' if r['stage'] == 1 else 'after slow'})" for r in near) or "none"))
    return md


# ---------------------------------------------------------------- item 3: other microscopes


def other_section(e16: pd.DataFrame, starter: pd.DataFrame, e15: pd.DataFrame | None, res: dict, sweeps: dict) -> tuple[list[str], dict]:
    def per_seed(df):
        return [float(df[df.seed == s].groupby("specimen").error_pp.mean().mean()) for s in SEEDS]

    md = ["## 3. Other microscopes (189 images; every instrument unseen by starter-only and E16 models)", "",
          "Each image predicted only by the three outer models of the fold that held its specimen out; inference as "
          "`scripts/other_sem_eval.py`. MAE per seed: mean over the regions of a specimen, then over specimens; shown as "
          "mean over seeds (min-max). Within 5 pp: image x seed records. Each cell: **starter-only / E16 / E15**. "
          "PFIB and Zeiss were seen by E15 (not by E16).", "",
          "| SEM | Detector | Dwell | Images | MAE (pp), starter-only | MAE (pp), E16 | MAE (pp), E15 | Within 5 pp |",
          "|---|---|---|---|---|---|---|---|"]
    nums = {}
    sets = {"starter": starter, "e16": e16, "e15": e15}

    def add(label_cells, fn):
        d = {k: None if df is None else df[fn(df)] for k, df in sets.items()}
        ps = {k: None if x is None or x.empty else per_seed(x) for k, x in d.items()}
        w = {k: None if x is None or x.empty else f"{int((x.error_pp <= TOL).sum())}/{len(x)}" for k, x in d.items()}
        md.append(f"| {label_cells} | {d['e16'].file_id.nunique()} | {sm.seeds_txt(ps['starter'])} | {sm.seeds_txt(ps['e16'])} | "
                  f"{'n/a' if ps['e15'] is None else sm.seeds_txt(ps['e15'])} | "
                  f"{w['starter']} / {w['e16']} / {w['e15'] or 'n/a'} |")
        return {"starter": ps["starter"], "e16": ps["e16"], "e15": ps["e15"]}

    for sem in SEM_ORDER:
        for det in ("BSE", "SE", "InLens"):
            for cat in ("low", "high"):
                fn = (lambda s, d_, c: lambda df: (df["sem"] == s) & (df.detector == d_) & (df.dwell_cat == c))(sem, det, cat)
                if e16[fn(e16)].empty:
                    continue
                nums[f"{sem} {det} {cat}"] = add(f"{sem} | {det} | {'fast' if cat == 'low' else 'slow'}", fn)
    groups = {"fast BSE, all instruments": lambda d: (d.detector == "BSE") & (d.dwell_cat == "low"),
              **{f"fast BSE, {s}": (lambda s_: lambda d: (d["sem"] == s_) & (d.detector == "BSE") & (d.dwell_cat == "low"))(s)
                 for s in SEM_ORDER},
              "all 189": lambda d: d.file_id > -1}
    md += ["", "| Group | Images | MAE (pp), starter-only | MAE (pp), E16 | MAE (pp), E15 | Within 5 pp |",
           "|---|---|---|---|---|---|"]
    for g, fn in groups.items():
        nums[g] = add(g, fn)
    md += ["", f"E12 two-step rule on the 35 fast BSE images (plain mean over images, as E12). Each cell: "
           "**starter-only / E16 / E15**.", "", "All 35:", "", *side_by_side3(sweeps, "other_fast_bse", "all")]
    for sem in SEM_ORDER:
        n = int(res["sweep"][(res["sweep"].set == "other_fast_bse") & (res["sweep"].group == sem)].n.iloc[0])
        md += ["", f"{sem} ({n} images):", "", *side_by_side3(sweeps, "other_fast_bse", sem)]
    md += ["", "E16 wrong accepts on the fast BSE images, every τ:"]
    for t in TAUS:
        wrong = [r for r in res["other_rows"] if r["tau_pp"] == t and r["accepted"] and r["error_pp"] > TOL]
        md.append(f"- τ = {t:.1f}: " + ("; ".join(f"files {r['item']} {r['sem']} {r['roi']} {r['signed_error_pp']:+.2f} pp "
                                                  f"({'fast' if r['stage'] == 1 else 'after slow'})" for r in wrong) or "none"))
    return md, nums


# ---------------------------------------------------------------- items 4 and 5


def diagnosis_section(diag: pd.DataFrame) -> tuple[list[str], dict]:
    md = ["## 4. Diagnosis on the two Q980_9h_AC Overviews", "",
          "As the note that led to E16 (pilot `shell.py`): the labelled carbide is split into light and dark by a "
          "two-component Gaussian mixture on the smoothed slow BSE image; interior = label eroded by a 9 x 9 ellipse. "
          "Missed = share of that interior the fast BSE maps (three seeds averaged) do not call carbide. Errors: "
          "three-seed mean signed (pp). Each cell: **starter-only / E16 / E15** (E15 maps were not kept: n/a).", "",
          "| Overview | Light interior missed, fast (%) | Dark interior missed, fast (%) | Light interior missed, slow (%) | "
          "Fast BSE error (pp) | Slow BSE error (pp) |", "|---|---|---|---|---|---|"]
    nums = {}
    d = diag.set_index(["model", "roi"])
    for roi in sorted(diag.roi.unique()):
        a, b = d.loc[("starter-only", roi)], d.loc[("E16", roi)]
        nums[roi] = {k: {"starter": float(a[k]), "e16": float(b[k])}
                     for k in ("miss_light", "miss_dark", "miss_light_slow", "err_fast", "err_slow", "light_share_inner")}
        md.append(f"| {roi} | {triple(a.miss_light, b.miss_light, None, '{:.1f}')} | {triple(a.miss_dark, b.miss_dark, None, '{:.1f}')} | "
                  f"{triple(a.miss_light_slow, b.miss_light_slow, None, '{:.1f}')} | {triple(a.err_fast, b.err_fast, None, '{:+.2f}')} | "
                  f"{triple(a.err_slow, b.err_slow, None, '{:+.2f}')} |")
    return md, nums


def harm_section(e16: pd.DataFrame, starter: pd.DataFrame, e15: pd.DataFrame | None) -> tuple[list[str], dict]:
    md = ["## 5. Harm check on AsCast and Q980_0h_WC (no shell seen)", "",
          "Signed error, mean over seeds 0-2 (pp); positive = more carbide called than labelled, which painted shells "
          "could cause near carbides. Each cell: **starter-only / E16 / E15**.", "",
          "| Field | Fast BSE | Slow BSE |", "|---|---|---|"]
    nums = {}
    sets = {"starter": starter, "e16": e16, "e15": e15}

    def m(df, view, sel):
        return None if df is None else float(df[(df.view == view) & sel(df)].signed_error_pp.mean())
    for roi in sorted(r for r in e16.roi.unique() if r.rsplit("_", 2)[0] in NO_SHELL):
        sel = lambda df, r=roi: df.roi == r  # noqa: E731
        vals = {v: [m(sets[k], v, sel) for k in sets] for v in (FAST, SLOW)}
        nums[roi] = vals
        md.append(f"| {roi} | {triple(*vals[FAST], '{:+.2f}')} | {triple(*vals[SLOW], '{:+.2f}')} |")
    for sp in NO_SHELL:
        sel = lambda df, s=sp: df.specimen == s  # noqa: E731
        vals = {v: [m(sets[k], v, sel) for k in sets] for v in (FAST, SLOW)}
        nums[sp] = vals
        md.append(f"| **{sp}, 4 fields** | {triple(*vals[FAST], '{:+.2f}')} | {triple(*vals[SLOW], '{:+.2f}')} |")
    return md, nums


# ---------------------------------------------------------------- main


def read_optional(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=str(OUT), help="E16 inputs and outputs (default results/e16_shells)")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    if d.resolve() != OUT.resolve() and d.resolve().is_relative_to(R.resolve()):
        raise SystemExit(f"refusing {d}: E16 writes only to {OUT}")
    inputs = {k: d / f for k, f in (("e1", "e1_roi_results.csv"), ("held", "heldout.csv"), ("other", "other_roi_results.csv"),
                                     ("pairs", "fused_pairs.csv"), ("diag", "diagnosis.csv"))}
    for p in inputs.values():
        if not p.exists():
            raise SystemExit(f"missing {p}: run scripts/e16_evaluate.py first")

    # Checks before any E16 number is read.
    costs = e12.region_costs(Dataset(ROOT / "data/processed"))
    n_checked = sm.reproduce_starter(costs)
    print(f"check passed: the driver reproduces {n_checked} saved starter-only E12 sweep numbers", flush=True)
    starter_e1 = pd.read_csv(E1_STARTER).query("seed in @SEEDS")
    design = check_design_numbers(starter_e1)
    print(f"check passed: starter-only mean fast BSE error {design['mean_fast_bse_pp']:.4f} pp and Overview errors "
          f"{', '.join(f'{v:+.4f}' for v in design['overview_pp'].values())} pp match the design", flush=True)

    e16_e1 = pd.read_csv(inputs["e1"])
    e15_e1 = read_optional(E15["e1"])
    other16, other0, other15 = pd.read_csv(inputs["other"]), pd.read_csv(OTHER_STARTER), read_optional(E15["other"])
    images = sm.other_images(other16)
    if len(images) != 189:
        raise SystemExit(f"expected 189 images, got {len(images)}")
    m_items = sm.main_items(pd.read_csv(inputs["held"]), costs)
    o_items = sm.other_items(images, sm.pairs_e15(pd.read_csv(inputs["pairs"]), images))
    if len(o_items) != 35 or any(it["fused"] is None for it in o_items):
        raise SystemExit("expected 35 fast BSE images, each with a slow partner")
    res = sm.evaluate_rule(m_items, o_items, images)
    e12.write_csv(d / "e12_main_fields_rows.csv", res["main_rows"], e12.ROW_FIELDS)
    e12.write_csv(d / "e12_other_sem_fast_bse_rows.csv", res["other_rows"], e12.ROW_FIELDS)
    e12.write_csv(d / "e12_other_sem_single_step_rows.csv", res["single"])
    res["sweep"].to_csv(d / "sweep.csv", index=False)
    sweeps = {"starter": pd.read_csv(E12_DIR / "sweep.csv"), "e16": res["sweep"], "e15": read_optional(E15["sweep"])}

    v = verdict(e16_e1, starter_e1)
    md1, n1 = e1_section(e16_e1, starter_e1, e15_e1)
    md2 = e12_main_section(res, sweeps, read_optional(E15["main_rows"]))
    md3, n3 = other_section(other16, other0, other15, res, sweeps)
    md4, n4 = diagnosis_section(pd.read_csv(inputs["diag"]))
    md5, n5 = harm_section(e16_e1, starter_e1, e15_e1)
    pick = lambda df, s, g: None if df is None else df[(df.set == s) & (df.group == g) & (df.tau_pp == NAMED)].iloc[0].to_dict()  # noqa: E731
    numbers = {"verdict": v, "reading": READING, "starter_design_numbers": design, "e1": n1, "other": n3,
               "diagnosis": n4, "harm": n5,
               "e12_main": {k: pick(sweeps[k], "main", "all") for k in sweeps},
               "e12_other": {g: {k: pick(sweeps[k], "other_fast_bse", g) for k in sweeps} for g in ("all", *SEM_ORDER)},
               "starter_reproduction_numbers_checked": n_checked}
    (d / "numbers.json").write_text(json.dumps(numbers, indent=2, default=float) + "\n", encoding="utf-8")

    stamp = f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by `scripts/e16_summary.py`."
    head = ["# E16 (post hoc): outer segmenters trained with painted carbide shells", "",
            "> Post hoc for exactly the fields it is meant to fix (the idea came from the held-out errors); not a clean "
            "test. The starter-only models stay the headline. Choices fixed before the run: "
            "`logs/e16_choices_before_run.md`.", "", f"> {E15_NOTE}", "",
            f"Checks before any E16 number was read: the E12 driver, fed the starter-only inputs, reproduced all "
            f"{n_checked} saved starter-only E12 sweep numbers; the starter-only numbers named in the design "
            "(3.09 pp, -4.69 and -4.00 pp) come out of `results/e1_seeds012`."]
    tables = head + ["", *md1, "", *md2, "", *md3, "", *md4, "", *md5, "", "---", stamp]
    (d / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")

    ov = v["overview_pp"]
    e1f = n1[FAST]
    summary = head + [
        "", f"## Verdict (fixed reading): **{v['verdict']}**", "",
        "| Condition for \"helped\" | Starter-only | E16 | Holds |", "|---|---|---|---|",
        f"| Mean fast BSE error, 12 fields x 3 seeds, below 3.09 pp | {design['mean_fast_bse_pp']:.2f} | "
        f"{v['mean_fast_bse_pp']:.2f} | {'yes' if v['mean_below_3.09'] else 'no'} |",
        *[f"| {roi}: closer to the label (three-seed mean signed, pp) | {READING['overview_from_pp'][roi]:+.2f} | "
          f"{ov[roi]:+.2f} | {'yes' if abs(ov[roi]) < abs(READING['overview_from_pp'][roi]) else 'no'} |" for roi in ov],
        f"| No other field's three-seed mean error worse by more than 2 pp | - | largest change "
        f"{v['largest_worsening_pp']:+.2f} ({v['largest_worsening_field']}) | {'yes' if v['no_field_worse_by_more_than_2'] else 'no'} |",
        "", "\"Did not help\" = neither of the first two conditions holds; \"mixed\" = anything else that is not \"helped\". "
        "Field error = mean over the three seeds of |error|.", "",
        "## Headline numbers (starter-only / E16 / E15)", "",
        "| Quantity | Value |", "|---|---|",
        f"| Fast BSE MAE, 12 fields, mean of 3 trainings (pp) | {triple(np.mean(e1f['starter']['mae']), np.mean(e1f['e16']['mae']), None if e1f['e15'] is None else np.mean(e1f['e15']['mae']))} |",
        f"| Slow BSE MAE (pp) | {triple(np.mean(n1[SLOW]['starter']['mae']), np.mean(n1[SLOW]['e16']['mae']), None if n1[SLOW]['e15'] is None else np.mean(n1[SLOW]['e15']['mae']))} |",
        *[f"| E12 at τ = {NAMED} pp, 12 fields: {lab} | {triple(*[None if numbers['e12_main'][k] is None else numbers['e12_main'][k][key] for k in ('starter', 'e16', 'e15')], fmt)} |"
          for lab, key, fmt in (("wrong accepts", "wrong_accepts", "{:.0f}"), ("coverage", "coverage", "{:.2f}"),
                                ("error, all fields (pp)", "mae_all_pp", "{:.2f}"), ("slow scans", "slow_scans", "{:.0f}"))],
        *[f"| E12 at τ = {NAMED} pp, 35 fast BSE other-microscope images: {lab} | {triple(*[None if numbers['e12_other']['all'][k] is None else numbers['e12_other']['all'][k][key] for k in ('starter', 'e16', 'e15')], fmt)} |"
          for lab, key, fmt in (("wrong accepts", "wrong_accepts", "{:.0f}"), ("coverage", "coverage", "{:.2f}"),
                                ("error, all (pp)", "mae_all_pp", "{:.2f}"))],
        *[f"| {roi}: light interior missed on the fast scan (%) | {triple(n4[roi]['miss_light']['starter'], n4[roi]['miss_light']['e16'], None, '{:.1f}')} |"
          for roi in n4],
        "", "Full tables (items 1 to 5 of the design): `tables.md`. Independent recomputation: `check.md` "
        "(`scripts/e16_check.py`). Training log: `logs/e16_training_log.csv`.", "", "---", stamp]
    (d / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
