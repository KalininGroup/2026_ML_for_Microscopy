"""Build demo/index.html: one offline page, "You are at the microscope. Is this fast scan enough?".

    .venv/Scripts/python.exe -I -u scripts/make_demo_page.py --predict-e16   # GPU, once: E16 maps of the two
                                                                           # Q980_9h_AC Overviews -> cache/demo_e16/
    .venv/Scripts/python.exe -I -u scripts/make_demo_page.py                 # CPU: writes demo/index.html

Every number on the page is read here from the result files (never typed in) and listed with its source file
in the page's Sources section; tests/test_demo_page.py re-reads the files and compares. Masks come from the
cached starter-only maps (cache/probs/outer_*); the E16 maps of the two Overviews are predicted once with
scripts/e16_evaluate.py's own loop and checked equal, fraction for fraction, to results/e16_shells/e1_roi_results.csv.
Part 2 (new metal, the blind test) reads its numbers from results/e19_new_metal/ (score_readers.csv, score_images.csv,
numbers.json, manifest.csv), the five labelled images and their hand labels only through scripts/e19_predict.py's
guard (guarded_inputs, imported), and the three trainings' maps of the refused image from cache/fig_new_metal/
(written by scripts/fig_new_metal.py --predict, which checks them against results/e19_new_metal/predictions.csv).
Never reads tools/label_new_metal. Writes only demo/ and cache/demo_e16/.
"""

from __future__ import annotations

import argparse
import base64
import gc
import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = ROOT / "demo" / "index.html"
E16_CACHE = ROOT / "cache" / "demo_e16"
TRAP_FOLD = "outer_Q980_9h_AC"
TRAP_ROIS = ("Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella")
SEEDS = (0, 1, 2)
TAU = 2.5  # the named value of the E12 sweep
MAX_BYTES = 8 * 1024 * 1024

F_E12 = "results/e12_seed_agreement_rule"
F_ROWS = f"{F_E12}/main_fields_rows.csv"
F_OTHER_ROWS = f"{F_E12}/other_sem_fast_bse_rows.csv"
F_SWEEP = f"{F_E12}/sweep.csv"
F_FRESH = "results/e23_fresh_models/trios.csv"
F_FRESH_AVG = "results/e23_fresh_models/averages.csv"
F_SUMMARY = f"{F_E12}/summary.md"
F_INNER = f"{F_E12}/inner_rows.csv"
F_DIAG = "results/e16_shells/diagnosis.csv"
F_E16_ROWS = "results/e16_shells/e12_main_fields_rows.csv"
F_E16_E1 = "results/e16_shells/e1_roi_results.csv"
F_E17 = "results/e17_combined/numbers.json"
F_INDEX = "data/processed/index.json"
F_SOURCE = "data/source.json"
F_E19_CHOICES = "logs/e19_choices_before_run.md"
F_E19_DONE = "results/e19_new_metal/summary.md"
F_E19_READERS = "results/e19_new_metal/score_readers.csv"
F_E19_IMAGES = "results/e19_new_metal/score_images.csv"
F_E19_NUMBERS = "results/e19_new_metal/numbers.json"
F_E19_MANIFEST = "results/e19_new_metal/manifest.csv"
F_E19_PROV = "results/e19_new_metal/predict_provenance.json"
F_E19_MAPS = "cache/fig_new_metal/check.json"
E19_MAPS = ROOT / "cache" / "fig_new_metal"
E19_SET = "starter"
E19_FOLDS = ("outer_AsCast", "outer_Q980_0h_WC", "outer_Q980_9h_AC")

SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
FIELD_ORDER = [f"{s}_{k}_{e}" for s in SPECIMENS for k in ("Overview", "Detail") for e in ("Nital", "Vilella")]
MODEL_SETS = (("starter", "Starter images only"), ("e15", "+ images from 2 other microscopes"),
              ("e16", "+ painted shells"), ("e17", "+ both"))


# ------------------------------------------------------------------ E16 maps (GPU, once)


def predict_e16(tta_batch: int = 4) -> int:
    """E16 mean-sigmoid maps of the two Q980_9h_AC Overviews (fast and slow BSE, seeds 0-2), through
    scripts/e16_evaluate.py's predict_diag_maps with its E16 checkpoint guard. Each map must give the
    E16 E1 fraction exactly."""
    import importlib.util

    import torch

    spec = importlib.util.spec_from_file_location("e16_evaluate", ROOT / "scripts" / "e16_evaluate.py")
    e16 = importlib.util.module_from_spec(spec)
    sys.modules["e16_evaluate"] = e16
    spec.loader.exec_module(e16)
    from reliable_sem.core import Dataset

    e16.check_model_e16.e16 = True
    e16.ev.check_model = e16.check_model_e16  # refuses any checkpoint without the E16 shell settings
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Dataset(ROOT / "data/processed")
    maps = e16.predict_diag_maps(ROOT / "runs_e16", SEEDS, dev, tta_batch, dataset)
    e1 = pd.read_csv(ROOT / F_E16_E1).set_index(["seed", "roi", "view"])
    check = {}
    for (s, roi, view), m in sorted(maps.items()):
        frac = float(np.mean(m.astype(np.float32) > 0.5))
        want = float(e1.loc[(s, roi, view), "predicted_fraction"])
        check[f"{roi} {view} seed{s}"] = {"fraction": frac, "e1_fraction": want, "equal": frac == want}
        d = E16_CACHE / f"seed{s}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{roi}__{view}.npy", m)
    ok = all(v["equal"] for v in check.values())
    (E16_CACHE / "check.json").write_text(json.dumps({"all_equal_to_e1": ok, "maps": check,
                                                       "written": datetime.now().astimezone().isoformat(timespec="seconds")},
                                                      indent=2) + "\n", encoding="utf-8")
    del maps
    gc.collect()
    print(json.dumps(check, indent=1))
    print(f"all maps give the E16 E1 fractions exactly: {ok}")
    return 0 if ok else 1


# ------------------------------------------------------------------ numbers, each with its source file

MINUS = "−"


def signed(x: float, nd: int = 2) -> str:
    return f"{x:+.{nd}f}".replace("-", MINUS)


def plain(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace("-", MINUS)


def pct(frac: float, nd: int = 1) -> str:
    return f"{100 * frac:.{nd}f} %"


class Numbers:
    """Every number shown as static text: key -> value, its text on the page, what it is, its source file."""

    def __init__(self):
        self.items: dict[str, dict] = {}

    def add(self, key: str, value, text: str, what: str, source: str):
        if key in self.items:
            raise KeyError(key)
        if not (ROOT / source.split(" ")[0]).exists():
            raise FileNotFoundError(source)
        self.items[key] = {"value": value, "text": text, "what": what, "source": source}
        return value

    def __call__(self, key: str) -> str:
        return f'<span class="num" data-num="{key}">{html.escape(self.items[key]["text"])}</span>'


def md_row(path: str, label: str) -> list[str]:
    """Cells of the summary.md table row that starts with `label`."""
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        if line.startswith(f"| {label} |"):
            return [c.strip() for c in line.strip().strip("|").split("|")][1:]
    raise ValueError(f"{label} not in {path}")


def collect(N: Numbers) -> dict:
    """Read the result files. Returns the page data (fields etc.); static numbers go into N."""
    index = json.loads((ROOT / F_INDEX).read_text(encoding="utf-8"))
    regions = {r["roi"]: r for r in index["regions"]}
    rows = pd.read_csv(ROOT / F_ROWS)
    main_rows = rows[rows["set"] == "main"]
    sweep = pd.read_csv(ROOT / F_SWEEP)

    # the 5-point tolerance: recount every τ's wrong accepts from the rows and match sweep.csv
    tol = 5.0
    for tau, g in main_rows.groupby("tau_pp"):
        s = sweep[(sweep["set"] == "main") & (sweep["group"] == "all") & np.isclose(sweep["tau_pp"], tau)].iloc[0]
        if int((g["accepted"] & (g["error_pp"] > tol)).sum()) != int(s["wrong_accepts"]):
            raise SystemExit(f"wrong accepts at τ {tau} do not recount with a {tol} pp tolerance")
    r25 = main_rows[np.isclose(main_rows["tau_pp"], TAU)].set_index("roi")
    if len(r25) != 12:
        raise SystemExit("expected 12 rows at the named τ")
    N.add("tau", TAU, plain(TAU, 1), "Agreement limit τ of the rule (the named value of the sweep)", F_SUMMARY)
    N.add("tol", tol, f"{tol:.0f}", "Wrong accept: accepted and more than this many points off (recounted for every τ)",
          F_SWEEP)

    fields = []
    for roi in FIELD_ORDER:
        r = r25.loc[roi]
        reg = regions[roi]
        fast = [float(r[f"fast_fraction_seed{s}"]) for s in SEEDS]
        fused = [float(r[f"fused_fraction_seed{s}"]) for s in SEEDS]
        fused_est = float(np.mean(fused))
        if not np.isnan(r["fused_estimate"]) and abs(fused_est - float(r["fused_estimate"])) > 1e-12:
            raise SystemExit(f"{roi}: fused estimate is not the mean of the three fused fractions")
        if abs(float(r["cost_slow"]) / float(r["cost_fast"]) - reg["views"]["bse_high"]["dwell_s"] /
               reg["views"]["bse_low"]["dwell_s"]) > 1e-9:
            raise SystemExit(f"{roi}: beam ratio is not the dwell ratio")
        _, kind, etch = roi.rsplit("_", 2)
        fields.append({
            "roi": roi, "specimen": str(r["specimen"]), "kind": kind, "etch": etch,
            "dwell_fast_us": round(reg["views"]["bse_low"]["dwell_s"] * 1e6, 3),
            "dwell_slow_us": round(reg["views"]["bse_high"]["dwell_s"] * 1e6, 3),
            "fast": fast, "fast_est": float(r["fast_estimate"]), "fast_range": float(r["fast_range_pp"]),
            "fused": fused, "fused_est": fused_est, "fused_range": float(100 * (max(fused) - min(fused))),
            "decision": str(r["decision"]), "rule_final": float(r["final_estimate"]),
            "rule_accepted": bool(r["accepted"]), "rule_slow": bool(r["slow_scan"]),
            "ref": float(r["reference_fraction"]), "cost_fast": float(r["cost_fast"]),
            "cost_slow": float(r["cost_slow"]), "cost_charged": float(r["cost_charged"]),
            "trap": roi in TRAP_ROIS,
        })
    centre = [round(100 * f["fast_est"]) for f in fields]
    far = max(abs(100 * v - c) for f, c in zip(fields, centre) for v in f["fast"] + f["fused"] + [f["ref"]])
    scale_half = int(np.ceil(far)) + 2

    # dwell and beam
    nital = next(f for f in fields if f["etch"] == "Nital")
    vil = next(f for f in fields if f["etch"] == "Vilella")
    N.add("dwell_fast_nital", nital["dwell_fast_us"], plain(nital["dwell_fast_us"], 1),
          "Fast BSE dwell, Nital fields (µs per pixel)", F_INDEX)
    N.add("dwell_fast_vilella", vil["dwell_fast_us"], plain(vil["dwell_fast_us"], 1),
          "Fast BSE dwell, Vilella fields (µs per pixel)", F_INDEX)
    N.add("dwell_slow", nital["dwell_slow_us"], f"{nital['dwell_slow_us']:.0f}", "Slow BSE dwell (µs per pixel)", F_INDEX)
    N.add("slow_cost_nital", nital["cost_slow"] / nital["cost_fast"], f"{nital['cost_slow'] / nital['cost_fast']:.0f}",
          "Beam of one slow scan in fast scans, Nital fields (cost_slow / cost_fast)", F_ROWS)
    N.add("slow_cost_vilella", vil["cost_slow"] / vil["cost_fast"], f"{vil['cost_slow'] / vil['cost_fast']:.0f}",
          "Beam of one slow scan in fast scans, Vilella fields", F_ROWS)

    # headline: the rule, always slow, always fast, on the 12 fields
    h = sweep[(sweep["set"] == "main") & (sweep["group"] == "all") & np.isclose(sweep["tau_pp"], TAU)].iloc[0]
    N.add("rule_wrong", int(h["wrong_accepts"]), str(int(h["wrong_accepts"])), "Rule, 12 fields: wrong accepts", F_SWEEP)
    N.add("rule_accepted", int(h["n_accepted"]), str(int(h["n_accepted"])), "Rule, 12 fields: accepted", F_SWEEP)
    N.add("rule_err", float(h["mae_all_pp"]), plain(h["mae_all_pp"]), "Rule, 12 fields: error, all fields (points)", F_SWEEP)
    N.add("rule_beam", float(h["raw_beam"]), plain(h["raw_beam"]), "Rule, 12 fields: beam (× fast)", F_SWEEP)
    N.add("rule_slow_scans", int(h["slow_scans"]), str(int(h["slow_scans"])), "Rule, 12 fields: slow scans", F_SWEEP)
    errs = [abs(f["rule_final"] - f["ref"]) * 100 for f in fields]
    beam = sum(f["cost_charged"] for f in fields) / sum(f["cost_fast"] for f in fields)
    if abs(np.mean(errs) - h["mae_all_pp"]) > 1e-9 or abs(beam - h["raw_beam"]) > 1e-9:
        raise SystemExit("the per-field rows do not give the sweep's headline")
    largest = max(e for e, f in zip(errs, fields) if f["rule_accepted"])
    oth = pd.read_csv(ROOT / F_OTHER_ROWS)
    oth = oth[np.isclose(oth["tau_pp"], TAU) & oth["accepted"].astype(str).isin(["1", "True"])]
    other_largest = float(oth["error_pp"].max())
    fresh = pd.read_csv(ROOT / F_FRESH).set_index(["trio", "set"])
    avg = pd.read_csv(ROOT / F_FRESH_AVG).groupby("set")[["always_fast_wrong", "bad_fast_accepted_as_is"]].sum()
    for key, label in (("main", "12 fields"), ("other", "other microscopes")):
        f_row = fresh.loc[("3-4-5", key)]
        N.add(f"fresh_{key}_wrong", int(f_row["wrong_accepts"]), str(int(f_row["wrong_accepts"])),
              f"Fresh models, {label}: wrong accepts", F_FRESH)
        N.add(f"fresh_{key}_acc", int(f_row["n_accepted"]), str(int(f_row["n_accepted"])),
              f"Fresh models, {label}: accepted", F_FRESH)
        share = 100 * (1 - avg.loc[key, "bad_fast_accepted_as_is"] / avg.loc[key, "always_fast_wrong"])
        N.add(f"caught_{key}", float(share), f"{share:.0f} %",
              f"All 20 trios, {label}: bad fast scans not accepted as they were", F_FRESH_AVG)
    N.add("other_largest", other_largest, plain(other_largest), "Rule, other microscopes: largest accepted error (points)",
          F_OTHER_ROWS)
    N.add("largest_acc", largest, plain(largest), "Rule, 12 fields: largest accepted error (points)", F_ROWS)
    N.add("margin", tol - largest, plain(tol - largest), "Margin of the zero: 5 minus the largest accepted error", F_ROWS)

    slow_err = float(np.mean([abs(f["fused_est"] - f["ref"]) * 100 for f in fields]))
    slow_beam = sum(f["cost_fast"] + f["cost_slow"] for f in fields) / sum(f["cost_fast"] for f in fields)
    slow_wrong = sum(abs(f["fused_est"] - f["ref"]) * 100 > tol for f in fields)
    md = md_row(F_SUMMARY, "always slow BSE fused, mean of 3 seeds")
    if (str(slow_wrong), f"{slow_err:.2f}", f"{slow_beam:.2f}") != (md[0], md[2], md[4]):
        raise SystemExit(f"always slow does not match {F_SUMMARY}: {md}")
    N.add("slow_err", slow_err, plain(slow_err), "Always slow (fused, mean of three), 12 fields: error (points)", F_SUMMARY)
    N.add("slow_beam", slow_beam, f"{slow_beam:.0f}", "Always slow, 12 fields: beam (× fast)", F_SUMMARY)
    N.add("slow_wrong", slow_wrong, str(slow_wrong), "Always slow, 12 fields: wrong accepts", F_SUMMARY)
    fast_err = float(np.mean([abs(f["fast_est"] - f["ref"]) * 100 for f in fields]))
    fast_wrong = sum(abs(f["fast_est"] - f["ref"]) * 100 > tol for f in fields)
    md = md_row(F_SUMMARY, "always fast BSE, mean of 3 seeds")
    if (str(fast_wrong), f"{fast_err:.2f}") != (md[0], md[2]):
        raise SystemExit(f"always fast does not match {F_SUMMARY}: {md}")
    N.add("fast_err", fast_err, plain(fast_err), "Always fast (mean of three), 12 fields: error (points)", F_SUMMARY)
    N.add("fast_wrong", fast_wrong, str(fast_wrong), "Always fast, 12 fields: wrong accepts", F_SUMMARY)

    # the trap: the two Q980_9h_AC Overviews, starter-only
    diag = pd.read_csv(ROOT / F_DIAG).set_index(["model", "roi"])
    e16_rows = pd.read_csv(ROOT / F_E16_ROWS)
    e16_rows = e16_rows[(e16_rows["set"] == "main") & np.isclose(e16_rows["tau_pp"], TAU)].set_index("roi")
    for roi in TRAP_ROIS:
        k = "n" if roi.endswith("Nital") else "v"
        f = next(x for x in fields if x["roi"] == roi)
        N.add(f"trap_{k}_range", f["fast_range"], plain(f["fast_range"]), f"{roi}: fast spread of the three trainings (points)", F_ROWS)
        e = 100 * (f["fast_est"] - f["ref"])
        N.add(f"trap_{k}_err", e, signed(e), f"{roi}: fast error, mean of three (points)", F_ROWS)
        N.add(f"trap_{k}_label", f["ref"], pct(f["ref"]), f"{roi}: labelled carbide fraction", F_ROWS)
        N.add(f"trap_{k}_read", f["fast_est"], pct(f["fast_est"]), f"{roi}: fast reading, mean of three", F_ROWS)
        shown = {"s": ("mlight", "mdark", "mlight_slow", "efast", "eslow"),  # what the page shows
                 "p": ("mlight", "mlight_slow", "efast", "eslow") if k == "n" else ("efast",)}
        for model, tag in (("starter-only", "s"), ("E16", "p")):
            d = diag.loc[(model, roi)]
            for name, col, fmt, what in (
                    ("mlight", "miss_light", lambda v: f"{v:.0f} %", "light interior missed on the fast scan"),
                    ("mdark", "miss_dark", lambda v: f"{v:.0f} %", "dark interior missed on the fast scan"),
                    ("mlight_slow", "miss_light_slow", lambda v: f"{v:.0f} %", "light interior missed on the slow scan"),
                    ("efast", "err_fast", signed, "fast BSE error, three-seed mean (points)"),
                    ("eslow", "err_slow", signed, "slow BSE error, three-seed mean (points)")):
                if name in shown[tag]:
                    N.add(f"trap_{k}_{tag}_{name}", float(d[col]), fmt(float(d[col])), f"{roi}, {model}: {what}", F_DIAG)
        N.add(f"trap_{k}_lightshare", float(diag.loc[("starter-only", roi), "light_share_inner"]),
              f"{100 * diag.loc[('starter-only', roi), 'light_share_inner']:.0f} %",
              f"{roi}: light share of the labelled carbide interior", F_DIAG)
        er = e16_rows.loc[roi]
        if k == "v":
            continue
        N.add(f"trap_{k}_p_range", float(er["fast_range_pp"]), plain(er["fast_range_pp"]),
              f"{roi}, E16: fast spread of the three trainings (points)", F_E16_ROWS)
        N.add(f"trap_{k}_p_decision", str(er["decision"]), str(er["decision"]).replace("_", " "),
              f"{roi}, E16: decision of the rule at τ = 2.5", F_E16_ROWS)

    # where it fails
    e17 = json.loads((ROOT / F_E17).read_text(encoding="utf-8"))
    at = e17["e12_at_named_tau"]
    if float(at["other_all"]["starter"]["tau_pp"]) != TAU:
        raise SystemExit("E17 numbers are not at the named τ")
    model_sets = []
    for key, name in MODEL_SETS:
        o, m = at["other_all"][key], at["main"][key]
        named = e17["other"]["wrong_accepts_named"][key][f"{TAU:.1f}"]
        if len(named) != int(o["wrong_accepts"]):
            raise SystemExit(f"{key}: named wrong accepts do not match the count")
        N.add(f"other_wrong_{key}", int(o["wrong_accepts"]), str(int(o["wrong_accepts"])),
              f"{name}: wrong accepts on the other microscopes' fast BSE images", F_E17)
        N.add(f"main_wrong_{key}", int(m["wrong_accepts"]), str(int(m["wrong_accepts"])),
              f"{name}: wrong accepts on the 12 held-out fields", F_E17)
        fe = float(e17["e1"]["bse_low"][key]["mean_rows"])
        N.add(f"fast_mae_{key}", fe, plain(fe), f"{name}: fast BSE error on the 12 fields, mean of three trainings (points)",
              F_E17)
        model_sets.append({"key": key, "name": name, "wrong": int(o["wrong_accepts"]), "n": int(o["n"]),
                           "named": named})
    n_other = {int(at["other_all"][k]["n"]) for k, _ in MODEL_SETS}
    if len(n_other) != 1:
        raise SystemExit("other-microscope image counts differ between model sets")
    N.add("other_n", n_other.pop(), str(int(at["other_all"]["starter"]["n"])),
          "Fast BSE images of the same fields from three other microscopes", F_E17)
    inner = sweep[(sweep["set"] == "inner") & (sweep["group"] == "all") & np.isclose(sweep["tau_pp"], TAU)].iloc[0]
    N.add("inner_wrong", int(inner["wrong_accepts"]), str(int(inner["wrong_accepts"])),
          "Inner folds (models trained on one specimen), τ = 2.5: wrong accepts", F_SWEEP)
    ir = pd.read_csv(ROOT / F_INNER)
    ir = ir[np.isclose(ir["tau_pp"], TAU) & ir["accepted"] & (ir["error_pp"] > tol)].sort_values("roi")
    if len(ir) != int(inner["wrong_accepts"]):
        raise SystemExit("inner wrong accepts do not recount")
    inner_named = []
    for i, r in enumerate(ir.itertuples()):
        N.add(f"inner_err_{i}", float(r.signed_error_pp), signed(r.signed_error_pp),
              f"Inner wrong accept: {r.roi} read by {r.inner_model} (points)", F_INNER)
        inner_named.append(r.roi)
    if not (ROOT / F_E19_CHOICES).exists() or not (ROOT / F_E19_DONE).exists():
        raise SystemExit(f"missing {F_E19_CHOICES} or {F_E19_DONE}: the blind test must have been run")

    source = json.loads((ROOT / F_SOURCE).read_text(encoding="utf-8"))
    return {"fields": fields, "scale_half": scale_half, "tau": TAU, "tol": tol, "model_sets": model_sets,
            "inner_named": inner_named, "source": source}


# ------------------------------------------------------------------ part 2: new metal (the blind test)


def e19_condition(m) -> str:
    """'16 % Cr, 800 °C, 0 h, water-quenched' from a row of results/e19_new_metal/manifest.csv (heating rate left out)."""
    temp, _, hold, cool = [x.strip() for x in str(m["condition"]).split(",")]
    return f"{m['alloy']}, {temp.replace(' C', ' °C')}, {hold}, {cool}"


def collect_e19(N: Numbers) -> dict:
    """The 15 starter-only readings of the blind test and the numbers part 2 shows, each with its source file."""
    r = pd.read_csv(ROOT / F_E19_READERS)
    r = r[r["set"] == E19_SET].copy()
    if len(r) != 15 or set(r["fold"]) != set(E19_FOLDS) or r["page_id"].nunique() != 5:
        raise SystemExit(f"{F_E19_READERS}: expected 5 images x 3 readers of the starter-only models")
    nums = json.loads((ROOT / F_E19_NUMBERS).read_text(encoding="utf-8"))
    v = nums["verdict_starter_only"]
    tau, tol = float(nums["tau_pp"]), float(nums["tolerance_pp"])
    if tau != TAU or tol != 5.0:
        raise SystemExit("the blind test used another limit or tolerance")
    if (r["accepted"] != (r["range_pp"] <= tau)).any() or (r["wrong_accept"] != (r["accepted"] & (r["error_pp"] > tol))).any():
        raise SystemExit(f"{F_E19_READERS}: decisions do not recount")
    if abs(r.groupby("fold")["error_pp"].mean().mean() - v["mean_error_pp"]) > 1e-9:
        raise SystemExit("mean error does not recount from the readings")
    man = pd.read_csv(ROOT / F_E19_MANIFEST).set_index("row")
    img = pd.read_csv(ROOT / F_E19_IMAGES)
    img = img[img["set"] == E19_SET].set_index(["fold", "page_id", "seed"])

    images = []
    for row, g in r.groupby("row", sort=True):
        g = g.set_index("fold")
        if g["reference"].nunique() != 1:
            raise SystemExit(f"row {row}: references differ")
        ref = float(g["reference"].iloc[0])
        key = f"nm_r{row}"
        N.add(f"{key}_label", ref, pct(ref), f"New metal, row {row} ({g['page_id'].iloc[0]}): hand-labelled carbide fraction",
              F_E19_READERS)
        cells = []
        for fold in E19_FOLDS:
            x = g.loc[fold]
            k = f"{key}_{fold.split('_', 1)[1].lower()}"
            N.add(f"{k}_read", float(x["estimate"]), pct(x["estimate"]),
                  f"New metal, row {row}, models without {fold.split('_', 1)[1]}: reading (mean of three trainings)", F_E19_READERS)
            N.add(f"{k}_err", float(x["signed_error_pp"]), signed(x["signed_error_pp"]),
                  f"New metal, row {row}, models without {fold.split('_', 1)[1]}: error (points)", F_E19_READERS)
            N.add(f"{k}_range", float(x["range_pp"]), plain(x["range_pp"]),
                  f"New metal, row {row}, models without {fold.split('_', 1)[1]}: spread of the three trainings (points)",
                  F_E19_READERS)
            cells.append({"fold": fold, "key": k, "accepted": bool(x["accepted"]), "bad": bool(x["error_pp"] > tol)})
        images.append({"row": int(row), "page_id": str(g["page_id"].iloc[0]), "key": key,
                       "condition": e19_condition(man.loc[row]), "cells": cells})

    acc = r[r["accepted"]]
    N.add("nm_n", len(r), str(len(r)), "New metal: readings (5 images x 3 readers, starter-only models)", F_E19_READERS)
    N.add("nm_acc", len(acc), str(len(acc)), "New metal: readings accepted (spread of the three trainings at most 2.5 points)",
          F_E19_READERS)
    largest = float(acc["error_pp"].max())
    N.add("nm_largest", largest, plain(largest, 1), "New metal: largest error among the accepted readings (points)",
          F_E19_READERS)
    bad = r[r["error_pp"] > tol]
    if len(bad) != 1 or bool(bad["accepted"].iloc[0]):
        raise SystemExit("expected exactly one reading more than 5 points off, refused")
    bad = bad.iloc[0]
    N.add("nm_bad_n", len(r[r["error_pp"] > tol]), "1", "New metal: readings more than 5 points off", F_E19_READERS)
    N.add("nm_bad_err", float(bad["error_pp"]), plain(bad["error_pp"], 0),
          "New metal: error of the one bad reading (points)", F_E19_READERS)
    N.add("nm_bad_read", float(bad["estimate"]), pct(bad["estimate"]), "New metal: the bad reading", F_E19_READERS)
    N.add("nm_bad_label", float(bad["reference"]), pct(bad["reference"]), "New metal: hand label of the bad reading's image",
          F_E19_READERS)
    N.add("nm_bad_range", float(bad["range_pp"]), plain(bad["range_pp"], 1),
          "New metal: spread of the three trainings behind the bad reading (points)", F_E19_READERS)
    seeds = []
    for s in SEEDS:
        f = float(img.loc[(bad["fold"], bad["page_id"], s), "fraction"])
        seeds.append(f)
        N.add(f"nm_bad_t{s + 1}", f, pct(f), f"New metal: the bad reading, training {s + 1} (seed {s})", F_E19_IMAGES)
    if abs(np.mean(seeds) - bad["estimate"]) > 1e-12 or abs(100 * (max(seeds) - min(seeds)) - bad["range_pp"]) > 1e-9:
        raise SystemExit("the three trainings do not give the bad reading")
    others = r[(r["page_id"] == bad["page_id"]) & (r["fold"] != bad["fold"])].sort_values("fold")
    for i, o in enumerate(others.itertuples()):
        N.add(f"nm_bad_o{i}", float(o.estimate), pct(o.estimate),
              f"New metal: the bad reading's image, read by the models without {o.fold.split('_', 1)[1]}", F_E19_READERS)
    refused_ok = r[~r["accepted"] & (r["error_pp"] <= tol)]
    N.add("nm_refused", int((~r["accepted"]).sum()), str(int((~r["accepted"]).sum())), "New metal: readings refused",
          F_E19_READERS)
    N.add("nm_refused_ok", len(refused_ok), str(len(refused_ok)), "New metal: refused readings within 5 points of the label",
          F_E19_READERS)
    N.add("nm_refused_ok_max", float(refused_ok["error_pp"].max()), plain(refused_ok["error_pp"].max(), 1),
          "New metal: largest error among the refused readings within 5 points (points)", F_E19_READERS)
    refs = r.groupby("page_id")["reference"].first()
    N.add("nm_ref_min", float(refs.min()), pct(refs.min()), "New metal: smallest hand-labelled fraction", F_E19_READERS)
    N.add("nm_ref_max", float(refs.max()), pct(refs.max()), "New metal: largest hand-labelled fraction", F_E19_READERS)
    zero = int((100 * refs <= tol).sum())
    N.add("nm_zero", zero, str(zero), "New metal: images an answer of 0 % would get within 5 points", F_E19_READERS)
    N.add("nm_mean_err", float(v["mean_error_pp"]), plain(v["mean_error_pp"]),
          "New metal: mean error, mean of the three readers (pass mark: at most 5 points)", F_E19_NUMBERS)
    N.add("nm_iou", float(v["mean_iou"]), plain(v["mean_iou"]),
          "New metal: mean overlap (IoU) with the hand label (pass mark: at least 0.6)", F_E19_NUMBERS)
    N.add("nm_iou_mark", float(nums["reading"]["mean_iou_at_least"]), f"{nums['reading']['mean_iou_at_least']:.1f}",
          "New metal: pass mark for the mean overlap", F_E19_NUMBERS)
    N.add("nm_err_mark", float(nums["reading"]["mean_error_at_most_pp"]), f"{nums['reading']['mean_error_at_most_pp']:.0f}",
          "New metal: pass mark for the mean error (points)", F_E19_NUMBERS)
    if v["verdict"] != "transfers" or v["wrong_accepts_total"] != 0:
        raise SystemExit("part 2 is written for the verdict 'transfers' with no wrong accept")
    return {"images": images, "bad_page": str(bad["page_id"]), "bad_fold": str(bad["fold"]), "bad_row": int(bad["row"]),
            "bad_condition": e19_condition(man.loc[int(bad["row"])]), "bad_seeds": seeds}


def outline_halo_layer(lab: np.ndarray) -> np.ndarray:
    """The label outline in ink over a light halo, so that it shows on dark and on light grey."""
    out = np.zeros(lab.shape + (4,), np.uint8)
    cs, _ = cv2.findContours(lab.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (255, 255, 255, 215), 4)
    cv2.drawContours(out, cs, -1, (*OVERLAY["label"], 255), 2)
    return out


def pictures_e19(nm: dict) -> dict:
    """Thumbnails of the five images (through scripts/e19_predict.py's guard) and the refused reading: the image, the
    hand label's outline and what each of the three trainings called (cache/fig_new_metal, checked there)."""
    import e19_predict as P

    check_p = ROOT / F_E19_MAPS
    check = json.loads(check_p.read_text(encoding="utf-8")) if check_p.exists() else {}
    if not check.get("all_within") or check.get("refused") != nm["bad_page"] or check.get("fold") != nm["bad_fold"]:
        raise SystemExit("run scripts/fig_new_metal.py --predict first (cache/fig_new_metal missing, not checked, or other)")
    prov = json.loads((ROOT / F_E19_PROV).read_text(encoding="utf-8"))
    inputs = P.guarded_inputs(P.ROOT, prov["reference_labeller"], allow_partial=True)  # refuses unless every check passes
    ims = {im["page_id"]: im for im in inputs["images"]}
    if {i["page_id"] for i in nm["images"]} != set(ims):
        raise SystemExit("the guard gave other images than the scored ones")
    pics = {"thumbs": {}}
    for i in nm["images"]:
        pics["thumbs"][i["page_id"]] = data_uri(resized(ims[i["page_id"]]["image"], 168), quality=72)
    size = 560
    im = ims[nm["bad_page"]]
    lab = im["labels"][inputs["reference"]]
    ref = resized(((lab == 1) | (lab == 2)).astype(np.float32), size) > 0.5
    called = []
    for s in SEEDS:
        m = np.load(E19_MAPS / f"{nm['bad_page']}_seed{s}.npy").astype(np.float32) > 0.5
        f = float(m.mean())  # the whole field, no unsure pixels left out: a check on the map, not the score
        frac = check["maps"][f"{nm['bad_page']} seed{s}"]["fraction"]
        if abs(frac - nm["bad_seeds"][s]) * 100 > 0.01 or abs(f - frac) * 100 > 0.5:
            raise SystemExit(f"seed {s}: the cached map does not give the scored reading")
        called.append(data_uri(rgba_layer(resized(m.astype(np.float32), size) > 0.5, OVERLAY["called"], 0.55), "png"))
        del m
    pics["bad"] = {"base": data_uri(resized(im["image"], size), quality=82), "label": data_uri(outline_halo_layer(ref), "png"),
                   "called": called}
    return pics


# ------------------------------------------------------------------ pictures


def data_uri(img: np.ndarray, kind: str = "webp", quality: int = 80) -> str:
    if kind == "webp":
        ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, quality])
        mime = "image/webp"
    else:
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        mime = "image/png"
    if not ok:
        raise RuntimeError("encoding failed")
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def resized(a: np.ndarray, size: int) -> np.ndarray:
    return a if a.shape[0] == size else cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)


OVERLAY = {"label": (25, 25, 25), "called": (224, 125, 37), "missed": (48, 114, 244)}  # BGR: ink, #257de0, #f47230


def rgba_layer(mask: np.ndarray, bgr: tuple, alpha: float) -> np.ndarray:
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[mask] = (*bgr, int(round(255 * alpha)))
    return out


def outline_layer(lab: np.ndarray) -> np.ndarray:
    out = np.zeros(lab.shape + (4,), np.uint8)
    cs, _ = cv2.findContours(lab.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (*OVERLAY["label"], 255), 2)
    return out


def best_window(score: np.ndarray, size: int, stride: int = 32) -> tuple[int, int]:
    """Top-left corner of the size x size window with the largest sum of `score` (first on ties)."""
    ii = cv2.integral(score.astype(np.float64))
    best, at = -1.0, (0, 0)
    for y in range(0, score.shape[0] - size + 1, stride):
        for x in range(0, score.shape[1] - size + 1, stride):
            s = ii[y + size, x + size] - ii[y, x + size] - ii[y + size, x] + ii[y, x]
            if s > best:
                best, at = s, (y, x)
    return at


def pictures(data: dict, N: Numbers) -> dict:
    import importlib.util

    from reliable_sem.core import Dataset

    ds = Dataset(ROOT / "data/processed")
    pics = {"fields": {}}
    for f in data["fields"]:
        fast, slow = ds.image(f["roi"], "bse_low"), ds.image(f["roi"], "bse_high")
        pics["fields"][f["roi"]] = {"fast": data_uri(resized(fast, 768)), "slow": data_uri(resized(slow, 768)),
                                    "thumb": data_uri(resized(fast, 144), quality=70)}

    # light / dark split exactly as results/e16_shells/diagnosis.csv (scripts/e16_evaluate.py, imported)
    spec = importlib.util.spec_from_file_location("e16_evaluate", ROOT / "scripts" / "e16_evaluate.py")
    e16 = importlib.util.module_from_spec(spec)
    sys.modules["e16_evaluate"] = e16
    spec.loader.exec_module(e16)
    diag = pd.read_csv(ROOT / F_DIAG).set_index(["model", "roi"])
    size = 512
    pics["trap"] = {}
    for roi in TRAP_ROIS:
        split = e16.light_dark_split(ds, roi)
        st_fast = e16.cached_masks(TRAP_FOLD, SEEDS, roi, "bse_low")
        st_slow = e16.cached_masks(TRAP_FOLD, SEEDS, roi, "bse_high")
        p_fast = [np.load(E16_CACHE / f"seed{s}/{roi}__bse_low.npy").astype(np.float32) > 0.5 for s in SEEDS]
        p_slow = [np.load(E16_CACHE / f"seed{s}/{roi}__bse_high.npy").astype(np.float32) > 0.5 for s in SEEDS]
        for model, fm, sm in (("starter-only", st_fast, st_slow), ("E16", p_fast, p_slow)):
            got = e16.miss_row(split, fm, sm)
            for c in ("miss_light", "miss_dark", "miss_light_slow", "err_fast", "err_slow"):
                if abs(float(got[c]) - float(diag.loc[(model, roi), c])) > 1e-6:
                    raise SystemExit(f"{roi} {model} {c}: masks give {got[c]}, {F_DIAG} has {diag.loc[(model, roi), c]}")
        lab, inn, light = split["lab"], split["inn"], split["light"]
        shell = light & inn

        def called(masks):
            return np.mean(masks, 0) > 0.5  # at least two of the three trainings

        missed = {"s_fast": shell & ~called(st_fast), "p_fast": shell & ~called(p_fast),
                  "p_slow": shell & ~called(p_slow)}
        y, x = best_window(missed["s_fast"].astype(np.float32), size)
        win = (slice(y, y + size), slice(x, x + size))
        slow_img = ds.image(roi, "bse_high")[win]
        fast_img = ds.image(roi, "bse_low")[win]
        t = {"window": [int(y), int(x), size],
             "slow": data_uri(slow_img, quality=88), "fast": data_uri(fast_img, quality=88),
             "label": data_uri(outline_layer(lab[win]), "png"),
             "s_called": data_uri(rgba_layer(called(st_fast)[win], OVERLAY["called"], 0.42), "png"),
             "s_missed": data_uri(rgba_layer(missed["s_fast"][win], OVERLAY["missed"], 0.88), "png"),
             "p_fast_called": data_uri(rgba_layer(called(p_fast)[win], OVERLAY["called"], 0.42), "png"),
             "p_fast_missed": data_uri(rgba_layer(missed["p_fast"][win], OVERLAY["missed"], 0.88), "png"),
             "p_slow_called": data_uri(rgba_layer(called(p_slow)[win], OVERLAY["called"], 0.42), "png"),
             "p_slow_missed": data_uri(rgba_layer(missed["p_slow"][win], OVERLAY["missed"], 0.88), "png")}
        pics["trap"][roi] = t
        del split, st_fast, st_slow, p_fast, p_slow, missed
        gc.collect()

    # painted training examples: scripts/e16_shells.py's own painting, as in results/e16_shells/preview.png
    import e16_shells as sh
    from ours.common import TrainingAccess, resolve_fold

    full = Dataset(ROOT / "data/processed_full")
    access = TrainingAccess(full, resolve_fold(full, sh.PREVIEW_FOLD))
    pics["painted"] = []
    for k in (3, 1):  # Q980_0h_WC_Overview_Nital slow BSE, AsCast_Overview_Vilella fast BSE
        roi, view, fval, tval = sh.PREVIEW[k]
        img = access.image(roi, view)
        m = sh.region_maps(sh.load_shell_labels(access, [roi])[roi], sh.SHELL["erode_px"])
        H, W = img.shape
        wh, ww = min(1024, H), min(1024, W)
        wt, wl = (H - wh) // 2, (W - ww) // 2
        sl = (slice(wt, wt + wh), slice(wl, wl + ww))
        grid = np.random.default_rng([0, k, sh.RNG_TAG]).uniform(sh.SHELL["field_min"], sh.SHELL["field_max"],
                                                                   sh.grid_shape(wh, ww, sh.SHELL["field_spacing_px"]))
        field = sh.make_field(grid, wh, ww, sh.SHELL["field_min"], sh.SHELL["field_max"])
        painted, info = sh.paint_window(img[sl], m.lab[sl], m.depth[sl], m.core[sl], m.matrix[sl], fval, tval, field,
                                        sh.SHELL["transition_px"])
        if not info["painted"]:
            raise SystemExit(f"{roi}: nothing painted")
        ct, cl = (wh - size) // 2, (ww - size) // 2
        a = img[sl][ct: ct + size, cl: cl + size]
        b = painted[ct: ct + size, cl: cl + size]
        i = len(pics["painted"])
        src = "scripts/e16_shells.py (PREVIEW, paint_window; as results/e16_shells/preview.png)"
        N.add(f"paint{i}_f", fval, plain(fval), f"Painted example {i + 1} ({roi}): shell share f", src)
        N.add(f"paint{i}_t", tval, plain(tval), f"Painted example {i + 1}: brightness t", src)
        N.add(f"paint{i}_delta", float(info["delta"]), f"{info['delta']:.0f}", f"Painted example {i + 1}: grey levels added",
              src)
        pics["painted"].append({"roi": roi, "view": view, "f": fval, "t": tval, "delta": float(info["delta"]),
                                "original": data_uri(a, quality=88), "painted": data_uri(b, quality=88)})
        del m, img, painted
        gc.collect()
    if any(r.startswith("Q980_9h_AC") for r, _ in access.loaded):
        raise SystemExit("the painted examples loaded a held-out region")
    N.add("paint_p", sh.SHELL["p"], f"{100 * sh.SHELL['p']:.0f} %", "Share of BSE training patches painted (E16)",
          "scripts/e16_shells.py")
    return pics


# ------------------------------------------------------------------ page


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def render(data: dict, pics: dict, N: Numbers) -> str:
    e = html.escape
    fields = data["fields"]

    # picker: one row per specimen, columns Overview Nital, Overview Vilella, Detail Nital, Detail Vilella
    picker = []
    for spec in SPECIMENS:
        picker.append(f'<div class="prow-h">{e(spec)}</div>')
        for f in fields:
            if f["specimen"] != spec:
                continue
            i = fields.index(f)
            picker.append(
                f'<button class="thumb" type="button" data-i="{i}" aria-label="{e(f["roi"].replace("_", " "))}">'
                f'<img src="{pics["fields"][f["roi"]]["thumb"]}" alt="" width="72" height="72">'
                f'<span class="tcap">{e(f["kind"])}<br>{e(f["etch"])}</span><span class="badge" aria-hidden="true"></span></button>')

    def trap_panel(roi: str, k: str, active: bool) -> str:
        t = pics["trap"][roi]
        name = "Nital" if k == "n" else "Vilella"
        y, x, s = t["window"]
        extra = (f"On the slow scan they still miss {N(f'trap_{k}_s_mlight_slow')} of it (error from the slow scan alone: "
                 f"{N(f'trap_{k}_s_eslow')} points)." if k == "n" else
                 f"On the slow scan this etch shows the shell, and they miss only {N(f'trap_{k}_s_mlight_slow')} "
                 f"(error from the slow scan alone: {N(f'trap_{k}_s_eslow')} points).")
        return f'''
<div class="tpanel" id="trap-{k}" role="tabpanel" aria-labelledby="tab-{k}"{'' if active else ' hidden'}>
 <div class="viewer">
  <div class="wipe" data-wipe>
   <div class="stage">
    <img class="base" src="{t['slow']}" alt="Slow BSE scan, Q980_9h_AC Overview {name}, 512 by 512 pixel crop">
    <div class="over"><img data-layer="called" src="{t['s_called']}" alt=""><img data-layer="missed" src="{t['s_missed']}" alt=""><img data-layer="label" src="{t['label']}" alt=""></div>
    <div class="divider" aria-hidden="true"></div>
    <span class="chip l">slow scan</span><span class="chip r">with layers</span>
   </div>
   <label class="range"><span>Wipe</span><input type="range" min="0" max="100" value="45" aria-label="Wipe between the plain slow scan and the layers"></label>
  </div>
  <p class="cap">Crop {s} × {s} pixels of the 1024 × 1024 field (rows {y}–{y + s}, columns {x}–{x + s}), chosen where the most shell is missed. Fractions are for the whole field.</p>
 </div>
 <div class="ttext">
  <div class="stats">
   <div><span class="k">Three readings agree within</span><span class="v">{N(f'trap_{k}_range')} points</span></div>
   <div><span class="k">Error of their mean</span><span class="v">{N(f'trap_{k}_err')} points</span></div>
   <div><span class="k">The rule</span><span class="v">accepts the fast scan</span></div>
  </div>
  <fieldset class="layers"><legend>Layers</legend>
   <label><input type="checkbox" data-toggle="label" checked><span class="sw sw-label"></span>Labelled carbide (outline)</label>
   <label><input type="checkbox" data-toggle="called" checked><span class="sw sw-called"></span>Carbide the models called on the fast scan (2 or 3 of 3 trainings)</label>
   <label><input type="checkbox" data-toggle="missed" checked><span class="sw sw-missed"></span>Missed light shell: labelled, light-toned, not called</label>
  </fieldset>
  <p>The three trainings read {N(f'trap_{k}_read')}; the label says {N(f'trap_{k}_label')}. They agree, so the rule accepts. Agreement cannot flag an error that every training makes.</p>
  <p>Here the carbides have a <b>dark core and a lighter shell</b>. The label counts both; the models mostly count the core. The light part is {N(f'trap_{k}_lightshare')} of the labelled carbide interior; on the fast scan the models miss {N(f'trap_{k}_s_mlight')} of it, and {N(f'trap_{k}_s_mdark')} of the dark core. {extra}</p>
  <div class="metal">
   <p><b>What the shell may be.</b> This fits a known change: in long heat treatments, M<sub>7</sub>C<sub>3</sub> eutectic carbides turn into M<sub>23</sub>C<sub>6</sub> from the outside in, and in BSE the M<sub>23</sub>C<sub>6</sub> shell is the lighter part (Wiengmoon, Chairuangsri and Pearce 2004, <i>ISIJ Int.</i> 44, 396). They report it for a 30&nbsp;% Cr iron and saw no clear effect up to about 28&nbsp;% Cr; this alloy has about 26&nbsp;% Cr (Guitar et al. 2023). No diffraction or composition map was done here: it fits, it is not shown.</p>
   <p>No shell was seen in the checked fields of the two training specimens, so none of the trainings could learn it. That fits why they agree.</p>
  </div>
 </div>
</div>'''

    trap_html = trap_panel(TRAP_ROIS[0], "n", True) + trap_panel(TRAP_ROIS[1], "v", False)

    # part 2: new metal
    nm, nmp = data["nm"], pics["nm"]
    heads = "".join(f'<th scope="col">Models trained<br>without {e(f.split("_", 1)[1])}</th>' for f in E19_FOLDS)
    nm_rows = []
    for im in nm["images"]:
        cells = []
        for c in im["cells"]:
            k = c["key"]
            cls = "bad" if c["bad"] else ("acc" if c["accepted"] else "ref")
            dec = "accepted" if c["accepted"] else "refused"
            cells.append(f'<td class="{cls}"><span class="rd">{N(f"{k}_read")}</span> <span class="er">{N(f"{k}_err")}</span>'
                         f'<span class="sub">spread {N(f"{k}_range")} · <span class="dc">{"✓" if c["accepted"] else "✕"} {dec}</span></span></td>')
        lab = N(f"{im['key']}_label")
        nm_rows.append(f'<tr><th scope="row"><img src="{nmp["thumbs"][im["page_id"]]}" alt="New-metal image: '
                       f'{e(im["condition"])}" width="64" height="64"><span class="cond">{e(im["condition"])}</span>'
                       f'<span class="lab">label {lab}</span></th>{"".join(cells)}</tr>')
    bad_without = e(nm["bad_fold"].split("_", 1)[1])
    nm_cells = []
    for i in range(4):
        layer = "" if i == 0 else f'<img src="{nmp["bad"]["called"][i - 1]}" alt="">'
        cap = f"Hand label: {N('nm_bad_label')}" if i == 0 else f"Training {i}: {N(f'nm_bad_t{i}')}"
        what = "the hand label's outline" if i == 0 else f"what training {i} called carbide"
        nm_cells.append(f'<div class="nm-cell"><div class="nm-pic" role="img" aria-label="Refused image with {what}">'
                        f'{layer}</div><span class="nm-cap">{cap}</span></div>')
    nm_pics = "".join(nm_cells)
    nm_html = f'''
 <div class="stats nm-stats">
  <div><span class="k">Readings accepted</span><span class="v">{N("nm_acc")} of {N("nm_n")}</span></div>
  <div><span class="k">Largest error among them</span><span class="v">{N("nm_largest")} points</span></div>
  <div><span class="k">Readings more than %%N:tol%% points off</span><span class="v">{N("nm_bad_n")}, refused</span></div>
 </div>
 <div class="nm">
  <div class="card nm-tab">
   <h3>Five images, three model sets</h3>
   <p class="small muted">Each column is one of the three model sets of part 1 (one U-Net trained three times, leaving out one original specimen). On the new specimens every set reads every image: 15 readings, each the mean of three trainings, accepted if the three agree within %%N:tau%% points.</p>
   <div class="nmt-wrap"><table class="nmt">
    <thead><tr><th scope="col">Image and hand label</th>{heads}</tr></thead>
    <tbody>{"".join(nm_rows)}</tbody>
   </table></div>
   <p class="note">Reading, then its error against the label in points. Pass marks written down beforehand: mean error at most {N("nm_err_mark")} points (here {N("nm_mean_err")}), mean overlap with the hand label at least {N("nm_iou_mark")} (here {N("nm_iou")}, only just), no wrong accept (none). {N("nm_refused")} readings were refused: the bad one, and {N("nm_refused_ok")} that were within {N("nm_refused_ok_max")} points.</p>
  </div>
  <figure class="card nm-fig">
   <h3>The refused reading</h3>
   <div class="nm-grid">{nm_pics}</div>
   <figcaption>
    <p><b>{e(nm["bad_condition"])}</b>, read by the models trained without {bad_without}. <span class="sw sw-called" style="width:12px;height:9px;vertical-align:0"></span> what each training called carbide; outline: the hand label. Each training calls part of the grey matrix carbide, by different amounts, so the three disagree by {N("nm_bad_range")} points and the rule refuses: {N("nm_bad_read")} against a label of {N("nm_bad_label")}, {N("nm_bad_err")} points off. The other two sets read this image as {N("nm_bad_o0")} and {N("nm_bad_o1")}, both accepted.</p>
    <p class="small muted">Each image is read as four 1024-pixel crops, so the straight edge across the middle is a crop border. Images: M. A. Guitar and U. P. Nayak, Zenodo <a href="https://doi.org/10.5281/zenodo.17952701">17952701</a> and <a href="https://doi.org/10.5281/zenodo.17722651">17722651</a>, CC BY 4.0; fields 39 µm wide, downsampled.</p>
   </figcaption>
  </figure>
 </div>
 <p class="nm-lim"><b>Limits.</b> These fields hold little carbide ({N("nm_ref_min")} to {N("nm_ref_max")}), so {N("tol")} points is an easy limit: answering “0 %” would pass on {N("nm_zero")} of the 5 images. Slow scans only, so the fast-scan step was not tested. One labeller; the same laboratory and alloy family; five images.</p>'''
    nm_css = (f'.nm-pic{{background-image:url({nmp["bad"]["base"]})}}'
              f'.nm-pic::after{{background-image:url({nmp["bad"]["label"]})}}')

    pn = pics["trap"][TRAP_ROIS[0]]
    painted = pics["painted"]
    p_names = [f'{p["roi"].split("_Overview")[0].split("_Detail")[0]}, {"slow" if p["view"] == "bse_high" else "fast"} scan' for p in painted]

    ms_rows = []
    max_w = max(m["wrong"] for m in data["model_sets"]) or 1
    for m in data["model_sets"]:
        k = m["key"]
        w = m["wrong"]
        bar = f'<span class="bar" style="width:{100 * w / max_w * 0.8:.1f}%"></span>' if w else ""
        ms_rows.append(f'<tr><th scope="row">{e(m["name"])}</th><td class="n">{N(f"fast_mae_{k}")}</td>'
                       f'<td class="n">{N(f"main_wrong_{k}")}</td>'
                       f'<td class="barcell"><span class="barwrap">{bar}<span class="bv">{N(f"other_wrong_{k}")} of {m["n"]}</span></span></td></tr>')
    named = "".join(
        f'<li><b>{e(m["name"])}:</b> {e("; ".join(x.replace(" pp ", " points ").replace(" -", " " + MINUS) for x in m["named"]) if m["named"] else "none")}</li>'
        for m in data["model_sets"])

    src_rows = "".join(
        f'<tr><td>{e(v["what"])}</td><td class="n">{e(v["text"])}</td><td><code>{e(v["source"])}</code></td></tr>'
        for v in N.items.values())
    src_rows += "".join(f'<tr><td>{e(a)}</td><td class="n">{e(b)}</td><td><code>{e(c)}</code></td></tr>' for a, b, c in (
        ("Per field: the three fast and fused fractions, spreads, the rule's decision and final reading, the label, beam",
         "12 rows", f"{F_ROWS} (τ = 2.5 rows)"),
        ("Field images (fast and slow BSE, 1024 × 1024 crops, shown at 768 px) and labels", "48 images",
         "data/processed (HCCI dataset, see credit)"),
        ("Starter-only masks of the trap (p > 0.5, three seeds)", "6 maps", "cache/probs/outer_Q980_9h_AC/seed0-2"),
        ("Painted-shell (E16) masks of the two Overviews, predicted for this page; each fraction equals the E16 E1 row",
         "12 maps", "cache/demo_e16/check.json, results/e16_shells/e1_roi_results.csv"),
        ("Light / dark split of the labelled carbide (Gaussian mixture on the slow scan); masks reproduce the diagnosis",
         "2 fields", "scripts/e16_evaluate.py, results/e16_shells/diagnosis.csv"),
        ("Literature: M23C6 shell on M7C3 in a 30 % Cr iron; no clear effect up to about 28 % Cr; this alloy about 26 % Cr",
         "Wiengmoon et al. 2004; Guitar et al. 2023", "04_Reference/Shell_Finding_and_New_Ideas_2026-12-15.md §1 (outside the repo)"),
        ("Blind test on new metal (E19): choices fixed and labels hashed before any model read an image; run once, "
         "2026-12-17", "run", f"{F_E19_CHOICES}, {F_E19_PROV}, {F_E19_DONE}"),
        ("New metal: the five labelled images and hand labels, read through the label guard; thumbnails at 168 px, the "
         "refused image at 560 px", "5 images", "Zenodo 17952701 and 17722651 (CC BY 4.0), scripts/e19_predict.py "
         "guarded_inputs, results/e19_new_metal/prepared.csv"),
        ("New metal: what each training of the refused reading called carbide (p > 0.5), made again for the figure; "
         "each fraction equals results/e19_new_metal/predictions.csv", "3 maps",
         f"{F_E19_MAPS} (scripts/fig_new_metal.py --predict)"),
    ))

    src = data["source"]
    authors = ", ".join(a.split()[-1] for a in src["authors"])
    payload = {"fields": fields, "tau": data["tau"], "tol": data["tol"], "scale_half": data["scale_half"],
               "nums": {k: {"value": v["value"], "text": v["text"], "source": v["source"]} for k, v in N.items.items()}}
    images = {"fields": pics["fields"],
              "e16": {"fast": [pn["p_fast_called"], pn["p_fast_missed"]], "slow": [pn["p_slow_called"], pn["p_slow_missed"]]},
              "painted": [{"original": p["original"], "painted": p["painted"]} for p in painted]}
    built = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")

    blind = ("The blind test in part 2 is small: five images, one labeller, little carbide. It shows the rule refusing a "
             "bad reading once on new specimens, not that it always will.")

    body = TEMPLATE
    for key, val in {
        "PICKER": "".join(picker),
        "TRAP": trap_html,
        "MS_ROWS": "".join(ms_rows),
        "NAMED": named,
        "SOURCES": src_rows,
        "P0_ORIG": painted[0]["original"], "P0_PAINT": painted[0]["painted"],
        "P0_NAME": e(p_names[0]), "P1_NAME": e(p_names[1]),
        "E16_BASE": pn["slow"], "E16_LABEL": pn["label"], "E16_CALLED": pn["p_fast_called"], "E16_MISSED": pn["p_fast_missed"],
        "DATA": _json(payload), "IMAGES": _json(images),
        "AUTHORS": e(authors), "DOI": e(src["doi"]), "LICENSE": e(src["license"].replace("-", " ")),
        "BLIND": blind, "BUILT": e(built), "NSRC": str(src_rows.count("<tr>")),
        "NEWMETAL": nm_html, "NM_CSS": nm_css,
    }.items():
        body = body.replace(f"%%{key}%%", val)
    for key in re.findall(r"%%N:([a-z0-9_]+)%%", body):
        body = body.replace(f"%%N:{key}%%", N(key))
    left = re.findall(r"%%[A-Z0-9_:a-z]+%%", body)
    if left:
        raise SystemExit(f"unfilled template keys: {left}")
    return body


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="scripts/make_demo_page.py">
<title>Is this fast scan enough? Carbide fraction from a fast SEM scan</title>
<style>
:root{
  --page:#f6f6f4; --surface:#ffffff; --ink:#191919; --ink2:#5f5f5f; --grid:#e7e7e7; --axis:#c2c2c2;
  --accent:#257de0; --accent-strong:#1b64be; --accent-wash:rgba(37,125,224,.10);
  --miss:#f47230; --band:rgba(25,25,25,.07); --border:rgba(11,11,11,.10); --shadow:0 1px 2px rgba(0,0,0,.04);
  --bad:#dc3c3d; --warn:#b26a00; --good:#006c10;
  color-scheme:light;
}
@media (prefers-color-scheme: dark){
  :root{
    --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#a3a3a3; --grid:#303030; --axis:#474747;
    --accent:#338ced; --accent-strong:#84b9f3; --accent-wash:rgba(51,140,237,.16);
    --miss:#e76624; --band:rgba(255,255,255,.08); --border:rgba(255,255,255,.10); --shadow:none;
    --bad:#eb6263; --warn:#fbb315; --good:#53c556;
    color-scheme:dark;
  }
}
*{box-sizing:border-box}
html{font-size:clamp(15px, .9vw, 17px); scroll-behavior:smooth; scroll-padding-top:64px}
@media (prefers-reduced-motion: reduce){ html{scroll-behavior:auto} }
body{margin:0; background:var(--page); color:var(--ink); font-family:system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.45}
a{color:var(--accent-strong)}
code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:.86em}
b{font-weight:600}
:focus-visible{outline:3px solid var(--accent); outline-offset:2px; border-radius:4px}
header.top{position:sticky; top:0; z-index:10; background:color-mix(in srgb, var(--page) 92%, transparent); backdrop-filter:blur(6px);
  border-bottom:1px solid var(--border)}
.top .in{max-width:1640px; margin:0 auto; padding:10px 28px; display:flex; align-items:center; gap:24px; flex-wrap:wrap}
.top h1{font-size:1.12rem; margin:0; font-weight:650; letter-spacing:-.01em}
.top h1 span{display:block; font-size:.8rem; font-weight:400; color:var(--ink2)}
.top nav{margin-left:auto; display:flex; gap:4px; flex-wrap:wrap}
.top nav a{color:var(--ink); text-decoration:none; padding:6px 10px; border-radius:6px; font-size:.9rem}
.top nav a:hover{background:var(--accent-wash)}
.top nav a b{color:var(--accent-strong); margin-right:4px}
main{max-width:1640px; margin:0 auto; padding:0 28px 40px}
section{padding:26px 0 30px; border-bottom:1px solid var(--border)}
section > h2{font-size:1.5rem; margin:0 0 4px; letter-spacing:-.015em; font-weight:650}
section > h2 .no{color:var(--accent-strong); margin-right:6px}
.lede{max-width:1180px; margin:0 0 14px; color:var(--ink)}
.defs{max-width:1180px; margin:-6px 0 16px; color:var(--ink2); font-size:.88rem}
.card{background:var(--surface); border:1px solid var(--border); border-radius:10px; box-shadow:var(--shadow); padding:14px 16px}
.card h3{font-size:.95rem; margin:0 0 8px; font-weight:600}
.muted{color:var(--ink2)}
.small{font-size:.86rem}
.num{font-variant-numeric:tabular-nums; white-space:nowrap}

/* part 1 */
.play{display:grid; grid-template-columns:minmax(260px,330px) minmax(340px, calc(100vh - 330px)) minmax(330px,1fr); gap:20px; align-items:start}
.picker{display:grid; grid-template-columns:repeat(4,1fr); gap:6px}
.prow-h{grid-column:1/-1; font-size:.78rem; color:var(--ink2); margin-top:6px; font-weight:600; letter-spacing:.02em}
.prow-h:first-child{margin-top:0}
.thumb{position:relative; padding:0; border:2px solid transparent; border-radius:7px; background:none; cursor:pointer; color:var(--ink); text-align:left}
.thumb img{display:block; width:100%; height:auto; aspect-ratio:1; border-radius:5px; filter:saturate(0)}
.thumb .tcap{display:block; font-size:.7rem; line-height:1.15; padding:2px 1px 0; color:var(--ink2)}
.thumb[aria-current="true"]{border-color:var(--accent)}
.thumb .badge{position:absolute; top:3px; right:3px; min-width:18px; height:18px; padding:0 4px; border-radius:9px; font-size:.68rem; font-weight:700;
  display:none; align-items:center; justify-content:center; background:var(--surface); color:var(--ink); border:1px solid var(--border)}
.thumb.done .badge{display:flex}
.thumb.done.bad .badge{background:var(--bad); color:#fff; border-color:transparent}
.thumb.done.near .badge{background:#fbb315; color:#0b0b0b; border-color:transparent}
.tally{margin-top:14px}
.tally table{width:100%; border-collapse:collapse; font-size:.88rem}
.tally tbody th{white-space:nowrap}
.tally th,.tally td{padding:4px 4px; border-bottom:1px solid var(--grid); text-align:right}
.tally th:first-child,.tally td:first-child{text-align:left}
.tally thead th{font-weight:500; color:var(--ink2); font-size:.74rem; vertical-align:bottom}
.tally tbody tr.you th{color:var(--accent-strong)}
.tally .cnt{font-size:.8rem; color:var(--ink2); margin:0 0 6px}
.full{font-size:.78rem; color:var(--ink2); margin:8px 0 0}
.btn-row{display:flex; gap:8px; flex-wrap:wrap; margin-top:8px}
.btn-row[hidden],.rule-s[hidden]{display:none}
button.b{font:inherit; font-size:.92rem; padding:9px 14px; border-radius:8px; border:1.5px solid var(--accent); background:var(--surface); color:var(--accent-strong); cursor:pointer; font-weight:600}
button.b:hover:not(:disabled){background:var(--accent-wash)}
button.b.primary{background:var(--accent); color:#fff}
button.b.primary:hover:not(:disabled){background:var(--accent-strong); border-color:var(--accent-strong)}
button.b:disabled{opacity:.4; cursor:default}
button.b kbd{font:inherit; font-size:.72rem; font-weight:600; border:1px solid currentColor; border-radius:4px; padding:0 4px; margin-left:6px; opacity:.75}
button.ghost{font:inherit; font-size:.8rem; background:none; border:none; color:var(--ink2); text-decoration:underline; cursor:pointer; padding:4px 0}
.fieldview{min-width:0}
.fv-img{position:relative; width:100%; aspect-ratio:1; background:#000; border-radius:8px; overflow:hidden}
.fv-img img{width:100%; height:100%; display:block; object-fit:contain}
.fv-img .chip{top:8px; left:8px}
.fv-head{display:flex; align-items:baseline; gap:10px; margin:0 0 6px; flex-wrap:wrap}
.fv-head h3{margin:0; font-size:1.02rem; font-weight:650}
.seg{display:inline-flex; border:1px solid var(--border); border-radius:8px; overflow:hidden; margin-left:auto}
.seg button{font:inherit; font-size:.8rem; padding:4px 10px; border:none; background:var(--surface); color:var(--ink); cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--accent); color:#fff}
.seg[hidden]{display:none}
.cap{font-size:.8rem; color:var(--ink2); margin:6px 0 0}
.side{display:flex; flex-direction:column; gap:12px; min-width:0}
.scale svg{width:100%; max-width:470px; height:auto; display:block}
.scale .gridl{stroke:var(--grid); stroke-width:1}
.scale .tick{stroke:var(--axis); stroke-width:1}
.scale .axis{stroke:var(--axis); stroke-width:1}
.scale .axl{fill:var(--ink2); font-size:13px}
.scale .rowl{fill:var(--ink2); font-size:13.5px}
.scale .dot{fill:var(--accent); stroke:var(--surface); stroke-width:2}
.scale .brk{stroke:var(--ink2); stroke-width:1.5}
.scale .brt{fill:var(--ink); font-size:13.5px; font-weight:600}
.scale .lab{stroke:var(--ink); stroke-width:2}
.scale .labt{fill:var(--ink); font-size:14px; font-weight:600}
.scale .band{fill:var(--band)}
.scale .nt{fill:var(--ink2); font-size:13.5px; font-style:italic}
.spread{font-size:1rem; margin:2px 0 0}
.spread .num{font-weight:650}
.reveal{border-left:3px solid var(--accent); padding:4px 0 4px 12px}
.reveal[hidden]{display:none}
.verdict{font-weight:600; margin:0 0 8px; display:flex; gap:8px; align-items:flex-start}
.verdict .ic{flex:none; width:22px; height:22px; border-radius:11px; display:inline-flex; align-items:center; justify-content:center; font-size:.8rem; color:#fff}
.verdict.ok .ic{background:var(--good)} .verdict.near .ic{background:#fbb315; color:#0b0b0b} .verdict.bad .ic{background:var(--bad)}
table.cmp{border-collapse:collapse; width:100%; font-size:.86rem}
table.cmp th,table.cmp td{padding:4px 6px; border-bottom:1px solid var(--grid); text-align:right}
table.cmp th:first-child,table.cmp td:first-child{text-align:left}
table.cmp td.dec{text-align:left}
table.cmp thead th{color:var(--ink2); font-weight:500; font-size:.76rem}
.why{font-size:.86rem; margin:8px 0 0}
.rule-s{font-size:.8rem; color:var(--ink2); margin:10px 0 0}
.trapnote{font-size:.88rem; margin:8px 0 0; padding:8px 10px; background:var(--accent-wash); border-radius:6px}
.legend-s{font-size:.78rem; color:var(--ink2); margin:2px 0 0}
.legend-s i{display:inline-block; width:10px; height:10px; border-radius:5px; background:var(--accent); margin:0 4px -1px 0}
.legend-s u{display:inline-block; width:2px; height:11px; background:var(--ink); margin:0 4px -1px 8px; text-decoration:none}
.legend-s s{display:inline-block; width:14px; height:10px; background:var(--band); border:1px solid var(--axis); margin:0 4px -1px 8px}

/* wipe viewers */
.stage{position:relative; width:100%; aspect-ratio:1; overflow:hidden; border-radius:8px; background:#000; touch-action:none; cursor:ew-resize; user-select:none}
.stage img{position:absolute; inset:0; width:100%; height:100%; display:block; image-rendering:auto; pointer-events:none}
.stage .over{position:absolute; inset:0}
.stage .divider{position:absolute; top:0; bottom:0; width:2px; margin-left:-1px; background:#fff; box-shadow:0 0 0 1px rgba(0,0,0,.35)}
.stage .divider::after{content:""; position:absolute; top:50%; left:50%; width:22px; height:22px; margin:-11px 0 0 -11px; border-radius:11px; background:#fff; box-shadow:0 0 0 1px rgba(0,0,0,.35)}
.chip{position:absolute; top:8px; font-size:.72rem; padding:2px 7px; border-radius:10px; background:rgba(0,0,0,.62); color:#fff; pointer-events:none}
.chip.l{left:8px} .chip.r{right:8px}
label.range{display:flex; align-items:center; gap:10px; font-size:.8rem; color:var(--ink2); margin-top:6px}
label.range input{flex:1; accent-color:var(--accent)}

/* part 2 */
.nm-stats{grid-template-columns:repeat(3, auto); margin:0 0 14px}
.nm{display:grid; grid-template-columns:minmax(520px, 1.2fr) minmax(340px, 1fr); gap:20px; align-items:start}
.nm .small{margin:0 0 10px; max-width:720px}
.nmt-wrap{overflow-x:auto}
table.nmt{border-collapse:collapse; width:100%; font-size:.88rem}
table.nmt th,table.nmt td{padding:6px 8px; border-bottom:1px solid var(--grid); text-align:right; vertical-align:middle}
table.nmt thead th{color:var(--ink2); font-weight:500; font-size:.76rem; vertical-align:bottom}
table.nmt thead th:first-child{text-align:left}
table.nmt tbody th{text-align:left; font-weight:400; display:grid; grid-template-columns:64px 1fr; column-gap:10px; align-items:center; min-width:250px}
table.nmt tbody th img{grid-row:1/3; display:block; width:64px; height:64px; border-radius:5px}
table.nmt .cond{font-size:.82rem; line-height:1.25; align-self:end}
table.nmt .lab{font-size:.82rem; color:var(--ink2); align-self:start}
table.nmt .lab .num{color:var(--ink); font-weight:600}
table.nmt td .rd{font-weight:650; font-size:.98rem}
table.nmt td .er{font-size:.78rem; color:var(--ink2)}
table.nmt td .sub{display:block; font-size:.74rem; color:var(--ink2); white-space:nowrap}
table.nmt td.acc .dc{color:var(--good); font-weight:600}
table.nmt td.ref .dc{color:var(--ink2); font-weight:600}
table.nmt td.bad{background:color-mix(in srgb, var(--bad) 13%, transparent); box-shadow:inset 3px 0 0 var(--bad)}
table.nmt td.bad .er{color:var(--bad); font-weight:600}
table.nmt td.bad .dc{color:var(--ink); font-weight:700}
.nm-fig{margin:0}
.nm-grid{display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:10px; max-width:min(100%, calc(100vh - 190px))}
.nm-cell{min-width:0}
.nm-pic{position:relative; width:100%; aspect-ratio:1; background-size:cover; background-position:center; border-radius:6px; overflow:hidden; background-color:#000}
.nm-pic img{position:absolute; inset:0; width:100%; height:100%; display:block}
.nm-pic::after{content:""; position:absolute; inset:0; background-size:cover; background-position:center}
.nm-cap{display:block; font-size:.84rem; margin:3px 0 0}
.nm-cap .num{font-weight:650}
.nm-fig figcaption p{margin:10px 0 0; font-size:.88rem; max-width:640px}
.nm-fig figcaption p.small{font-size:.78rem}
.nm-lim{max-width:1180px; margin:14px 0 0; font-size:.9rem; color:var(--ink2)}
.nm-lim b{color:var(--ink)}
%%NM_CSS%%

/* part 3 */
.tabs{display:flex; gap:6px; margin:0 0 12px}
.tabs button{font:inherit; font-size:.9rem; padding:7px 14px; border-radius:8px; border:1px solid var(--border); background:var(--surface); color:var(--ink); cursor:pointer}
.tabs button[aria-selected="true"]{border-color:var(--accent); background:var(--accent-wash); color:var(--accent-strong); font-weight:600}
.tpanel{display:grid; grid-template-columns:minmax(320px, min(600px, calc(100vh - 230px))) minmax(320px, 1fr); gap:24px; align-items:start}
.tpanel[hidden]{display:none}
.ttext p{margin:0 0 10px; max-width:640px}
.stats{display:grid; grid-template-columns:repeat(3, auto); gap:6px 22px; justify-content:start; margin:0 0 12px}
.stats .k{display:block; font-size:.76rem; color:var(--ink2)}
.stats .v{display:block; font-size:1.3rem; font-weight:650; letter-spacing:-.01em}
fieldset.layers{border:1px solid var(--border); border-radius:8px; padding:8px 12px 6px; margin:0 0 12px; max-width:640px}
fieldset.layers legend{font-size:.76rem; color:var(--ink2); padding:0 4px}
fieldset.layers label{display:flex; align-items:center; gap:8px; font-size:.86rem; margin:0 0 4px; cursor:pointer}
fieldset.layers input{accent-color:var(--accent); width:16px; height:16px; margin:0}
.sw{flex:none; width:22px; height:14px; border-radius:3px; display:inline-block}
.sw-label{border:2px solid #191919; background:#d4d4d4}
.sw-called{background:linear-gradient(rgba(37,125,224,.5),rgba(37,125,224,.5)),#d4d4d4}
.sw-missed{background:linear-gradient(rgba(244,114,48,.9),rgba(244,114,48,.9)),#d4d4d4}
.metal{max-width:640px; font-size:.9rem; border-left:3px solid var(--axis); padding:2px 0 2px 12px; margin:14px 0 0}
.metal p{margin:0 0 6px}

/* part 4 */
.shell{display:grid; grid-template-columns:repeat(2, minmax(280px, min(440px, calc(100vh - 300px)))) minmax(320px,1fr); gap:20px; align-items:start}
.shell .seg{margin:0 0 8px}
table.res{border-collapse:collapse; width:100%; font-size:.9rem; margin:0 0 10px}
table.res th,table.res td{padding:5px 8px; border-bottom:1px solid var(--grid); text-align:right}
table.res th:first-child{text-align:left; font-weight:500}
table.res thead th{color:var(--ink2); font-weight:500; font-size:.78rem}
table.res tr.hl td{font-weight:650}
.note{font-size:.84rem; color:var(--ink2); margin:8px 0 0}
.tag{display:inline-block; font-size:.72rem; font-weight:600; padding:1px 7px; border-radius:9px; border:1px solid var(--ink2); color:var(--ink2); vertical-align:2px; margin-left:6px}

/* part 5 */
.limits{display:grid; grid-template-columns:minmax(420px, 1.1fr) minmax(320px, 1fr); gap:24px; align-items:start}
table.ms{border-collapse:collapse; width:100%; font-size:.9rem}
table.ms th,table.ms td{padding:7px 8px; border-bottom:1px solid var(--grid); text-align:right; vertical-align:middle}
table.ms th:first-child{text-align:left; font-weight:500}
table.ms thead th{color:var(--ink2); font-weight:500; font-size:.76rem; vertical-align:bottom}
td.barcell{width:36%; text-align:left}
.barwrap{display:flex; align-items:center; gap:8px; height:20px}
.bar{display:block; height:16px; background:var(--accent); border-radius:0 4px 4px 0}
.bv{font-size:.86rem; white-space:nowrap}
details{font-size:.82rem; color:var(--ink2); margin-top:8px}
details summary{cursor:pointer; color:var(--ink)}
details.srcd{font-size:.9rem}
details ul{margin:6px 0 0; padding-left:18px}
ul.lim{margin:0; padding-left:18px}
ul.lim li{margin:0 0 8px}

/* sources */
.srcs{width:100%; border-collapse:collapse; font-size:.78rem}
.srcs th,.srcs td{padding:3px 6px; border-bottom:1px solid var(--grid); text-align:left; vertical-align:top}
.srcs td.n{text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums}
.srcs thead th{color:var(--ink2); font-weight:500}
footer{max-width:1640px; margin:0 auto; padding:16px 28px 40px; font-size:.82rem; color:var(--ink2)}

@media (max-width: 1180px){
  html{scroll-padding-top:104px}
  .play{grid-template-columns:minmax(250px,300px) 1fr}
  .play .side{grid-column:1/-1}
  .shell{grid-template-columns:1fr 1fr}
  .shell .res-col{grid-column:1/-1}
  .nm{grid-template-columns:1fr}
  .nm-fig{max-width:720px}
}
@media (max-width: 860px){
  .play,.tpanel,.shell,.limits,.nm{grid-template-columns:1fr}
  .nm-stats{grid-template-columns:1fr 1fr}
}
</style>
</head>
<body>
<header class="top"><div class="in">
 <h1>Is this fast scan enough?<span>Carbide area fraction in high-chromium cast iron, from a fast SEM scan</span></h1>
 <nav aria-label="Parts">
  <a href="#play"><b>1</b>Pick a field</a><a href="#newmetal"><b>2</b>New specimens</a><a href="#trap"><b>3</b>The trap</a><a href="#shell"><b>4</b>Teaching the shell</a><a href="#limits"><b>5</b>Where it fails</a><a href="#sources">Sources</a>
 </nav>
</div></header>
<main>
<noscript><p><b>This page needs JavaScript for the interactive parts.</b> All numbers are also in the Sources table at the end.</p></noscript>

<section id="play" aria-labelledby="h-play">
 <h2 id="h-play"><span class="no">1</span>You are at the microscope. Is this fast scan enough?</h2>
 <p class="lede">Each field has a fast backscattered-electron (BSE) scan. A U-Net, trained three times on the other two specimens only, reads the carbide area fraction from it: three readings. <b>Accept</b> their mean, or <b>scan slowly</b> and pay for it. Decide first; then see what the rule did and what the label says.</p>
 <p class="defs"><b>Points</b> are percentage points of carbide area. <b>Beam</b> is dwell time × pixels, counted in fast scans: the fast scan dwells %%N:dwell_fast_nital%% µs (Nital fields) or %%N:dwell_fast_vilella%% µs (Vilella) per pixel, the slow scan %%N:dwell_slow%% µs, so one slow scan costs %%N:slow_cost_nital%% or %%N:slow_cost_vilella%% fast scans. It compares scans within this dataset; it is not an electron dose.</p>
 <div class="play">
  <div>
   <div class="picker" role="group" aria-label="The 12 held-out fields (arrow keys move)">%%PICKER%%</div>
   <div class="tally card" aria-live="polite">
    <h3>Running tally</h3>
    <p class="cnt" id="t-count">No field done yet.</p>
    <table>
     <thead><tr><th></th><th>Wrong accepts</th><th>Error (points)</th><th>Beam (× fast)</th></tr></thead>
     <tbody>
      <tr class="you"><th>You</th><td id="t-you-w">–</td><td id="t-you-e">–</td><td id="t-you-b">–</td></tr>
      <tr><th>Rule</th><td id="t-rule-w">–</td><td id="t-rule-e">–</td><td id="t-rule-b">–</td></tr>
      <tr><th>Always slow</th><td id="t-slow-w">–</td><td id="t-slow-e">–</td><td id="t-slow-b">–</td></tr>
     </tbody>
    </table>
    <p class="full">Wrong accept: accepted and more than %%N:tol%% points off the label. All 12 fields, from the result files: rule %%N:rule_wrong%% wrong accepts, %%N:rule_accepted%% accepted, %%N:rule_err%% points, %%N:rule_beam%% × beam (%%N:rule_slow_scans%% slow scans); always slow %%N:slow_wrong%%, %%N:slow_err%% points, %%N:slow_beam%% ×; always fast %%N:fast_wrong%% wrong accepts, %%N:fast_err%% points.</p>
    <button class="ghost" type="button" id="reset">Start again</button>
   </div>
  </div>
  <div class="fieldview">
   <div class="fv-head"><h3 id="fv-title"></h3>
    <div class="seg" id="fv-seg" role="group" aria-label="Which scan to show" hidden><button type="button" data-v="fast" aria-pressed="true">Fast scan</button><button type="button" data-v="slow" aria-pressed="false">Slow scan</button></div>
   </div>
   <div class="fv-img"><img id="fv-img" alt=""><span class="chip" id="fv-chip"></span></div>
   <p class="cap" id="fv-cap"></p>
  </div>
  <div class="side">
   <div class="card scale">
    <h3>The three model readings</h3>
    <div id="scale"></div>
    <p class="spread" id="spread"></p>
    <p class="legend-s"><i></i>one training (rows: 1, 2, 3)<span id="lg-rev" hidden><u></u>label <s></s>within %%N:tol%% points of it</span></p>
   </div>
   <div class="card">
    <h3 id="ask">Your call</h3>
    <div class="btn-row" id="choose-row">
     <button class="b primary" type="button" id="b-accept">Accept fast reading<kbd>A</kbd></button>
     <button class="b" type="button" id="b-slow">Scan slowly<kbd>S</kbd></button>
    </div>
    <p class="rule-s" id="rule-s"><b>The rule, for comparison:</b> if the three readings agree within τ = %%N:tau%% points, accept. If not, take the slow scan, fuse it with the fast one, and accept if the three then agree within %%N:tau%%; otherwise give no answer. The rule has no fitted parameters; the %%N:tau%%-point limit was our choice, after seeing the errors.</p>
    <div class="reveal" id="reveal" hidden aria-live="polite"></div>
   </div>
  </div>
 </div>
</section>

<section id="newmetal" aria-labelledby="h-newmetal">
 <h2 id="h-newmetal"><span class="no">2</span>New specimens: the blind test</h2>
 <p class="lede">The same frozen models and rule read five slow scans of new specimens from the same laboratory: three of a 26 % Cr iron like ours after other heat treatments, two of a 16 % Cr iron, all with an etch the models never saw. A team member drew the carbide by hand before any model had read these images. The pass marks were written before any label was drawn.</p>
 %%NEWMETAL%%
</section>

<section id="trap" aria-labelledby="h-trap">
 <h2 id="h-trap"><span class="no">3</span>The trap: all three trainings agree, and all read low</h2>
 <p class="lede">The two Overview fields of Q980_9h_AC, the specimen with the 9-hour heat treatment. Drag across the slow scan to compare it with what the models did.</p>
 <div class="tabs" role="tablist" aria-label="Field">
  <button type="button" role="tab" id="tab-n" aria-controls="trap-n" aria-selected="true">Overview, Nital</button>
  <button type="button" role="tab" id="tab-v" aria-controls="trap-v" aria-selected="false" tabindex="-1">Overview, Vilella</button>
 </div>
 %%TRAP%%
</section>

<section id="shell" aria-labelledby="h-shell">
 <h2 id="h-shell"><span class="no">4</span>Teaching the shell <span class="tag">post hoc</span></h2>
 <p class="lede">Designed after seeing these errors: retrain the three models with a lighter shell painted into the carbides of the training images. No image of the 9-hour specimen is used in training.</p>
 <div class="shell">
  <div class="card">
   <h3>A painted training example</h3>
   <div class="seg" id="p-seg" role="group" aria-label="Example"><button type="button" data-p="0" aria-pressed="true">%%P0_NAME%%</button><button type="button" data-p="1" aria-pressed="false">%%P1_NAME%%</button></div>
   <div class="wipe" data-wipe>
    <div class="stage">
     <img class="base" id="p-orig" src="%%P0_ORIG%%" alt="Training image, original">
     <div class="over"><img id="p-paint" src="%%P0_PAINT%%" alt="Training image with a painted shell"></div>
     <div class="divider" aria-hidden="true"></div>
     <span class="chip l">original</span><span class="chip r">painted</span>
    </div>
    <label class="range"><span>Wipe</span><input type="range" min="0" max="100" value="50" aria-label="Wipe between original and painted"></label>
   </div>
   <p class="cap" id="p-cap0">%%N:paint_p%% of BSE training patches get a shell: carbide pixels nearest the edge (share f = %%N:paint0_f%%) are lightened by t = %%N:paint0_t%% of the carbide-to-matrix contrast (+%%N:paint0_delta%% grey levels). The label does not change.</p>
   <p class="cap" id="p-cap1" hidden>%%N:paint_p%% of BSE training patches get a shell: carbide pixels nearest the edge (share f = %%N:paint1_f%%) are lightened by t = %%N:paint1_t%% of the carbide-to-matrix contrast (+%%N:paint1_delta%% grey levels). The label does not change.</p>
  </div>
  <div class="card">
   <h3>The Nital Overview, read by the painted-shell models</h3>
   <div class="seg" id="e-seg" role="group" aria-label="Which scan the models read"><button type="button" data-e="fast" aria-pressed="true">From the fast scan</button><button type="button" data-e="slow" aria-pressed="false">From the slow scan</button></div>
   <div class="wipe" data-wipe>
    <div class="stage">
     <img class="base" src="%%E16_BASE%%" alt="Slow BSE scan, Q980_9h_AC Overview Nital, same crop as part 3">
     <div class="over"><img id="e-called" src="%%E16_CALLED%%" alt=""><img id="e-missed" src="%%E16_MISSED%%" alt=""><img src="%%E16_LABEL%%" alt=""></div>
     <div class="divider" aria-hidden="true"></div>
     <span class="chip l">slow scan</span><span class="chip r" id="e-chip">read from the fast scan</span>
    </div>
    <label class="range"><span>Wipe</span><input type="range" min="0" max="100" value="45" aria-label="Wipe between the plain slow scan and the painted-shell models' reading"></label>
   </div>
   <p class="cap">Same crop and colours as part 3: outline = label, <span class="sw sw-called" style="width:12px;height:9px;vertical-align:0"></span> called carbide, <span class="sw sw-missed" style="width:12px;height:9px;vertical-align:0"></span> missed light shell. Always drawn on the slow scan.</p>
  </div>
  <div class="res-col">
   <table class="res">
    <thead><tr><th>Q980_9h_AC Overview, Nital</th><th>From the fast scan</th><th>From the slow scan</th></tr></thead>
    <tbody>
     <tr><th>Error, starter-only models (points)</th><td>%%N:trap_n_s_efast%%</td><td>%%N:trap_n_s_eslow%%</td></tr>
     <tr class="hl"><th>Error, painted-shell models (points)</th><td>%%N:trap_n_p_efast%%</td><td>%%N:trap_n_p_eslow%%</td></tr>
     <tr><th>Light shell missed, starter-only</th><td>%%N:trap_n_s_mlight%%</td><td>%%N:trap_n_s_mlight_slow%%</td></tr>
     <tr class="hl"><th>Light shell missed, painted-shell</th><td>%%N:trap_n_p_mlight%%</td><td>%%N:trap_n_p_mlight_slow%%</td></tr>
    </tbody>
   </table>
   <p>From the slow scan, the painted-shell models find most of the shell: %%N:trap_n_p_eslow%% points. From the fast Nital scan they still miss it (%%N:trap_n_p_efast%%), and the three trainings still agree (spread %%N:trap_n_p_range%% points), so the rule's decision is still “%%N:trap_n_p_decision%%”. <b>Here only the slow scan shows the shell, and the rule cannot tell.</b></p>
   <p>On the Vilella Overview the shell shows even in the fast scan: from the fast scan, starter-only %%N:trap_v_s_efast%%, painted-shell %%N:trap_v_p_efast%% points.</p>
   <p class="note">Post hoc, on the fields it was meant to fix: not a clean test. The starter-only models stay the headline (parts 1 to 3).</p>
  </div>
 </div>
</section>

<section id="limits" aria-labelledby="h-limits">
 <h2 id="h-limits"><span class="no">5</span>Where it fails</h2>
 <div class="limits">
  <div class="card">
   <h3>Same rule (τ = %%N:tau%% points), four sets of models</h3>
   <table class="ms">
    <thead><tr><th>Models trained on</th><th>Fast-scan error of one model, 12 fields (points)</th><th>Wrong accepts, 12 fields</th><th>Wrong accepts, %%N:other_n%% fast scans from 3 other microscopes</th></tr></thead>
    <tbody>%%MS_ROWS%%</tbody>
   </table>
   <details><summary>Which images were wrongly accepted</summary><ul>%%NAMED%%</ul></details>
   <p class="note">Every retrained set reads the 12 fields better, yet still accepts wrong images from other microscopes. The first starter-only set accepts none, but a second one, trained afresh, accepts %%N:fresh_other_wrong%%.</p>
  </div>
  <div>
   <ul class="lim">
    <li><b>Three specimens, 12 fields.</b> Apart from the five new images of part 2, everything here comes from these three specimens.</li>
    <li><b>Post hoc.</b> The rule came after the preregistered rule failed, and τ = %%N:tau%% was written down after the per-field errors had been seen. On these 12 fields it is a description, not a test; the blind test of part 2 is a clean test, but a small one. The retrained models (part 4 and the table here) are post hoc too.</li>
    <li><b>With fresh models the zero fails.</b> Nine freshly trained models with the same rule and limit gave %%N:fresh_main_wrong%% wrong answer of %%N:fresh_main_acc%% on the 12 fields and %%N:fresh_other_wrong%% of %%N:fresh_other_acc%% on the other microscopes. Over all 20 ways to choose three of the six models per set, the rule did not accept %%N:caught_main%% and %%N:caught_other%% of the bad fast scans as they were.</li>
    <li><b>The zero is close.</b> The largest accepted error is %%N:largest_acc%% points on the 12 fields (%%N:margin%% inside the limit) and %%N:other_largest%% on the other microscopes.</li>
    <li><b>The same blind spot elsewhere.</b> Models trained on Q980_0h_WC alone (inner folds) accept both 9-hour Overviews at %%N:inner_err_0%% and %%N:inner_err_1%% points: %%N:inner_wrong%% wrong accepts.</li>
    <li><b>New specimens.</b> %%BLIND%%</li>
   </ul>
  </div>
 </div>
</section>

<section id="sources" aria-labelledby="h-sources">
 <h2 id="h-sources">Sources</h2>
 <p class="defs">Every number on this page is read from the result files by <code>scripts/make_demo_page.py</code>; <code>tests/test_demo_page.py</code> reads them again and compares. Paths are relative to the repository root. Built %%BUILT%%.</p>
 <details class="srcd"><summary>Every number and its file (%%NSRC%% rows)</summary>
 <table class="srcs"><thead><tr><th>What</th><th>Value</th><th>File</th></tr></thead><tbody>%%SOURCES%%</tbody></table></details>
</section>
</main>
<footer>
 Data: HCCI SEM dataset v1 by %%AUTHORS%%, Zenodo, DOI <a href="https://doi.org/%%DOI%%">%%DOI%%</a>, licensed %%LICENSE%%. Helios NanoLab, 10 kV. Images are 1024 × 1024 crops, downsampled or cropped and overlaid for this page.<br>
 New-metal images (part 2): M. A. Guitar and U. P. Nayak, Zenodo, DOI <a href="https://doi.org/10.5281/zenodo.17952701">10.5281/zenodo.17952701</a> and <a href="https://doi.org/10.5281/zenodo.17722651">10.5281/zenodo.17722651</a>, licensed CC BY 4.0; 2048 × 2048 pixel fields, downsampled and overlaid for this page.
</footer>

<script type="application/json" id="demo-data">%%DATA%%</script>
<script type="application/json" id="demo-images">%%IMAGES%%</script>
<script>
(() => {
"use strict";
const DATA = JSON.parse(document.getElementById("demo-data").textContent);
const IMG = JSON.parse(document.getElementById("demo-images").textContent);
const F = DATA.fields, TAU = DATA.tau, TOL = DATA.tol, HALF = DATA.scale_half;
const MINUS = "−";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const sgn = (v, nd = 2) => (v < 0 ? MINUS : "+") + Math.abs(v).toFixed(nd);
const pct = fr => (fr * 100).toFixed(1) + " %";
const fx = (v, nd = 2) => v.toFixed(nd).replace("-", MINUS);
const st = { cur: 0, choice: {}, view: "fast" };

function outcome(f, who) {
  if (who === "you") {
    const slow = st.choice[f.roi] === "slow";
    return { final: slow ? f.fused_est : f.fast_est, accepted: true, slow, beam: f.cost_fast + (slow ? f.cost_slow : 0) };
  }
  if (who === "rule") return { final: f.rule_final, accepted: f.rule_accepted, slow: f.rule_slow, beam: f.cost_charged };
  return { final: f.fused_est, accepted: true, slow: true, beam: f.cost_fast + f.cost_slow };
}
function tally(who) {
  let n = 0, wrong = 0, err = 0, beam = 0, fast = 0;
  for (const f of F) {
    if (!st.choice[f.roi]) continue;
    const o = outcome(f, who), e = Math.abs(o.final - f.ref) * 100;
    n++; err += e; beam += o.beam; fast += f.cost_fast;
    if (o.accepted && e > TOL) wrong++;
  }
  return { n, wrong, err: n ? err / n : null, beam: n ? beam / fast : null };
}
window.demoTally = tally;  // for checks: demoTally("rule") after all 12 fields

function decisionText(f) {
  if (f.decision === "accept_fast") return "Accept fast";
  if (f.decision === "accept_slow") return "Slow scan, accept";
  return "Slow scan, abstain";
}
function ruleWhy(f) {
  const r = fx(f.fast_range), t = TAU.toFixed(1);
  if (f.decision === "accept_fast") return `Rule: the three fast readings agree within ${r} points (≤ ${t}), so it accepts the fast scan.`;
  const fr = fx(f.fused_range);
  if (f.decision === "accept_slow") return `Rule: the fast readings spread ${r} points (> ${t}), so it takes the slow scan. Fused, they agree within ${fr} points (≤ ${t}): accept.`;
  return `Rule: the fast readings spread ${r} points (> ${t}), so it takes the slow scan. Fused, they still spread ${fr} points (> ${t}): abstain.`;
}

function scaleSVG(f, revealed, showSlow) {
  const W = 440, H = 214, L = 104, R = 14, yF = 72, yS = 142, yA = 190, D = [-12, 0, 12];
  const c = Math.round(f.fast_est * 100), lo = c - HALF, hi = c + HALF;
  const X = p => L + (p - lo) / (hi - lo) * (W - L - R);
  const clampX = x => Math.max(L, Math.min(W - R, x));
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${revealed ? "Readings, slow scan and label" : "Three fast-scan readings"} on a carbide-fraction scale">`;
  for (let p = Math.ceil(lo); p <= hi; p++) {
    const x = X(p).toFixed(1);
    if (p % 5 === 0) s += `<line class="gridl" x1="${x}" x2="${x}" y1="30" y2="${yA}"/><text class="axl" x="${x}" y="${yA + 18}" text-anchor="middle">${p} %</text>`;
    else s += `<line class="tick" x1="${x}" x2="${x}" y1="${yA - 4}" y2="${yA}"/>`;
  }
  s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${yA}" y2="${yA}"/>`;
  s += `<text class="rowl" x="0" y="${yF - 2}">Fast scan</text><text class="rowl" x="0" y="${yS - 2}">Slow scan</text>`;
  if (revealed) {
    const rp = f.ref * 100, x0 = clampX(X(rp - TOL)), x1 = clampX(X(rp + TOL)), xr = X(rp);
    s += `<rect class="band" x="${x0.toFixed(1)}" y="34" width="${(x1 - x0).toFixed(1)}" height="${yA - 34}"><title>Within ${TOL} points of the label</title></rect>`;
    s += `<line class="lab" x1="${xr.toFixed(1)}" x2="${xr.toFixed(1)}" y1="34" y2="${yA}"><title>Label: ${pct(f.ref)}</title></line>`;
    const anchor = xr < L + 50 ? "start" : xr > W - R - 50 ? "end" : "middle";
    s += `<text class="labt" x="${xr.toFixed(1)}" y="24" text-anchor="${anchor}">Label ${pct(f.ref)}</text>`;
  }
  const row = (vals, y, range, name) => {
    let out = "";
    const xs = vals.map(v => X(v * 100));
    const a = Math.min(...xs), b = Math.max(...xs), yb = y + 28;
    if (b - a >= 4) out += `<line class="brk" x1="${a.toFixed(1)}" x2="${b.toFixed(1)}" y1="${yb}" y2="${yb}"/><line class="brk" x1="${a.toFixed(1)}" x2="${a.toFixed(1)}" y1="${yb - 4}" y2="${yb}"/><line class="brk" x1="${b.toFixed(1)}" x2="${b.toFixed(1)}" y1="${yb - 4}" y2="${yb}"/>`;
    out += `<text class="brt" x="0" y="${y + 16}">spread ${fx(range)}</text>`;
    vals.forEach((v, i) => {
      out += `<circle class="dot" cx="${xs[i].toFixed(1)}" cy="${y + D[i]}" r="6.5"><title>${name}, training ${i + 1}: ${pct(v)}</title></circle>`;
    });
    return out;
  };
  s += row(f.fast, yF, f.fast_range, "Fast scan");
  if (showSlow) s += row(f.fused, yS, f.fused_range, "Slow scan, fused");
  else s += `<text class="nt" x="${((L + W - R) / 2).toFixed(1)}" y="${yS + 4}" text-anchor="middle">not taken</text>`;
  return s + "</svg>";
}

function renderPicker() {
  $$(".thumb").forEach(b => {
    const i = +b.dataset.i, f = F[i], ch = st.choice[f.roi];
    b.setAttribute("aria-current", i === st.cur ? "true" : "false");
    b.classList.toggle("done", !!ch);
    b.classList.remove("bad", "near");
    const badge = b.querySelector(".badge");
    let label = f.roi.replace(/_/g, " ");
    if (ch) {
      const o = outcome(f, "you"), e = Math.abs(o.final - f.ref) * 100;
      const cls = e > TOL ? "bad" : e >= 3 ? "near" : "";
      if (cls) b.classList.add(cls);
      badge.textContent = (e > TOL ? "✕" : "✓") + (ch === "slow" ? " S" : "");
      label += `. Done: ${ch === "slow" ? "scanned slowly" : "accepted fast"}, ${fx(e)} points off.`;
    }
    b.setAttribute("aria-label", label);
  });
}

function renderTally() {
  const t = { you: tally("you"), rule: tally("rule"), slow: tally("always") };
  const n = t.you.n;
  $("#t-count").textContent = n ? `${n} of ${F.length} fields done.` : "No field done yet.";
  for (const [k, v] of Object.entries(t)) {
    $(`#t-${k}-w`).textContent = n ? String(v.wrong) : "–";
    $(`#t-${k}-e`).textContent = n ? fx(v.err) : "–";
    $(`#t-${k}-b`).textContent = n ? fx(v.beam) : "–";
  }
}

function renderField() {
  const f = F[st.cur], ch = st.choice[f.roi], revealed = !!ch;
  const slowTaken = revealed && (ch === "slow" || f.rule_slow);
  if (!slowTaken) st.view = "fast";
  $("#fv-title").textContent = `${f.specimen} · ${f.kind} · ${f.etch}`;
  const view = st.view;
  $("#fv-img").src = IMG.fields[f.roi][view];
  $("#fv-img").alt = `${view === "fast" ? "Fast" : "Slow"} BSE scan of ${f.roi.replace(/_/g, " ")}`;
  $("#fv-chip").textContent = view === "fast" ? `fast scan · ${f.dwell_fast_us} µs per pixel` : `slow scan · ${f.dwell_slow_us} µs per pixel`;
  const seg = $("#fv-seg");
  seg.hidden = !slowTaken;
  $$("button", seg).forEach(b => b.setAttribute("aria-pressed", b.dataset.v === view ? "true" : "false"));
  let cap = "1024 × 1024 pixels, shown at 768. ";
  if (revealed && !slowTaken) cap += "No slow scan was taken for this field, by you or by the rule.";
  else if (slowTaken) cap += `Slow scan taken by ${ch === "slow" && f.rule_slow ? "you and the rule" : ch === "slow" ? "you" : "the rule"}.`;
  $("#fv-cap").textContent = cap;
  $("#scale").innerHTML = scaleSVG(f, revealed, slowTaken);
  $("#spread").innerHTML = `Spread of the three fast readings: <span class="num">${fx(f.fast_range)}</span> points. Mean: <span class="num">${pct(f.fast_est)}</span>.`;
  $("#lg-rev").hidden = !revealed;
  $("#b-accept").disabled = revealed;
  $("#b-slow").disabled = revealed;
  $("#choose-row").hidden = revealed;
  $("#rule-s").hidden = revealed;
  $("#ask").textContent = revealed ? "Your call, and what happened" : "Your call";
  const rv = $("#reveal");
  rv.hidden = !revealed;
  if (revealed) rv.innerHTML = revealHTML(f, ch);
  const nx = $("#b-next");
  if (nx) nx.addEventListener("click", next);
}

function revealHTML(f, ch) {
  const you = outcome(f, "you"), rule = outcome(f, "rule");
  const ey = (you.final - f.ref) * 100, er = (rule.final - f.ref) * 100, ay = Math.abs(ey);
  const cls = ay > TOL ? "bad" : ay >= 3 ? "near" : "ok";
  const icon = ay > TOL ? "✕" : ay >= 3 ? "!" : "✓";
  const did = ch === "slow" ? "You scanned slowly" : "You accepted the fast reading";
  const dir = ey < 0 ? "low" : "high";
  const msg = ay > TOL ? `${did}: ${fx(ay)} points ${dir}. A wrong accept.`
    : ay >= 3 ? `${did}: ${fx(ay)} points ${dir}. Within ${TOL}, but only just.`
    : `${did}: within ${fx(ay)} points of the label.`;
  const bx = o => (o.beam / f.cost_fast).toFixed(1).replace(/\.0$/, "") + "×";
  let h = `<p class="verdict ${cls}"><span class="ic" aria-hidden="true">${icon}</span><span>${msg}</span></p>`;
  h += `<table class="cmp"><thead><tr><th></th><th>Decision</th><th>Reading</th><th>Error (points)</th><th>Beam (× fast)</th></tr></thead><tbody>`;
  h += `<tr><th>You</th><td class="dec">${ch === "slow" ? "Slow scan, accept" : "Accept fast"}</td><td>${pct(you.final)}</td><td>${sgn(ey)}</td><td>${bx(you)}</td></tr>`;
  h += `<tr><th>Rule</th><td class="dec">${decisionText(f)}</td><td>${pct(rule.final)}</td><td>${sgn(er)}</td><td>${bx(rule)}</td></tr>`;
  h += `<tr><th>Label</th><td class="dec">reference</td><td>${pct(f.ref)}</td><td></td><td></td></tr></tbody></table>`;
  h += `<p class="why">${ruleWhy(f)}</p>`;
  if (f.trap) h += `<p class="trapnote">All three trainings agree and all read low. This is the trap: <a href="#trap">see part 3</a>.</p>`;
  const left = F.filter(x => !st.choice[x.roi]).length;
  h += `<div class="btn-row"><button class="b" type="button" id="b-next">${left ? "Next field" : "All 12 done: see the tally"}<kbd>N</kbd></button></div>`;
  return h;
}

function render() { renderPicker(); renderField(); renderTally(); }
function choose(kind) {
  const f = F[st.cur];
  if (st.choice[f.roi]) return;
  st.choice[f.roi] = kind;
  st.view = kind === "slow" ? "slow" : "fast";
  render();
}
function select(i) { st.cur = i; st.view = "fast"; render(); }
function next() {
  for (let k = 1; k <= F.length; k++) {
    const i = (st.cur + k) % F.length;
    if (!st.choice[F[i].roi]) { select(i); $(`.thumb[data-i="${i}"]`).focus(); return; }
  }
  $(".tally").scrollIntoView({ block: "nearest" });
}

$$(".thumb").forEach(b => {
  b.addEventListener("click", () => select(+b.dataset.i));
  b.addEventListener("keydown", ev => {
    const i = +b.dataset.i, step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 4, ArrowUp: -4 }[ev.key];
    if (step === undefined) return;
    ev.preventDefault();
    const j = (i + step + F.length) % F.length;
    $(`.thumb[data-i="${j}"]`).focus();
    select(j);
  });
});
$("#b-accept").addEventListener("click", () => choose("accept"));
$("#b-slow").addEventListener("click", () => choose("slow"));
$$("#fv-seg button").forEach(b => b.addEventListener("click", () => { st.view = b.dataset.v; renderField(); }));
$("#reset").addEventListener("click", () => { st.choice = {}; st.cur = 0; st.view = "fast"; render(); });
document.addEventListener("keydown", ev => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const tag = (ev.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  const k = ev.key.toLowerCase();
  if (k === "a") choose("accept");
  else if (k === "s") choose("slow");
  else if (k === "n" && st.choice[F[st.cur].roi]) next();
});

// wipe viewers
function initWipe(root) {
  const stage = $(".stage", root), over = $(".over", root), div = $(".divider", root), range = $("input[type=range]", root);
  const set = v => { v = Math.max(0, Math.min(100, v)); over.style.clipPath = `inset(0 0 0 ${v}%)`; div.style.left = v + "%"; range.value = v; };
  range.addEventListener("input", () => set(+range.value));
  let drag = false;
  const move = ev => { const r = stage.getBoundingClientRect(); set((ev.clientX - r.left) / r.width * 100); };
  stage.addEventListener("pointerdown", ev => { drag = true; stage.setPointerCapture(ev.pointerId); move(ev); });
  stage.addEventListener("pointermove", ev => { if (drag) move(ev); });
  stage.addEventListener("pointerup", () => { drag = false; });
  stage.addEventListener("pointercancel", () => { drag = false; });
  set(+range.value);
}
$$("[data-wipe]").forEach(initWipe);

// part 3: tabs and layers
const tabs = $$('[role="tab"]');
function showTab(t) {
  tabs.forEach(x => { const on = x === t; x.setAttribute("aria-selected", on ? "true" : "false"); x.tabIndex = on ? 0 : -1;
    document.getElementById(x.getAttribute("aria-controls")).hidden = !on; });
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => showTab(t));
  t.addEventListener("keydown", ev => {
    if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
    ev.preventDefault();
    const n = tabs[(i + (ev.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
    n.focus(); showTab(n);
  });
});
$$(".tpanel").forEach(p => $$("input[data-toggle]", p).forEach(cb => cb.addEventListener("change", () => {
  $$(`img[data-layer="${cb.dataset.toggle}"]`, p).forEach(im => { im.hidden = !cb.checked; });
})));

// part 4: painted examples, and what the painted-shell models read
$$("#p-seg button").forEach(b => b.addEventListener("click", () => {
  const i = +b.dataset.p;
  $$("#p-seg button").forEach(x => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
  $("#p-orig").src = IMG.painted[i].original; $("#p-paint").src = IMG.painted[i].painted;
  $("#p-cap0").hidden = i !== 0; $("#p-cap1").hidden = i !== 1;
}));
$$("#e-seg button").forEach(b => b.addEventListener("click", () => {
  const k = b.dataset.e;
  $$("#e-seg button").forEach(x => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
  $("#e-called").src = IMG.e16[k][0]; $("#e-missed").src = IMG.e16[k][1];
  $("#e-chip").textContent = `read from the ${k} scan`;
}));

render();
})();
</script>
</body>
</html>
"""


# ------------------------------------------------------------------ build


def build() -> int:
    check = json.loads((E16_CACHE / "check.json").read_text(encoding="utf-8")) if (E16_CACHE / "check.json").exists() else {}
    if not check.get("all_equal_to_e1"):
        raise SystemExit("run --predict-e16 first (cache/demo_e16 missing or not checked)")
    N = Numbers()
    data = collect(N)
    data["nm"] = collect_e19(N)
    pics = pictures(data, N)
    pics["nm"] = pictures_e19(data["nm"])
    page = render(data, pics, N)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    size = OUT.stat().st_size
    print(f"wrote {OUT.relative_to(ROOT)} ({size / 1024 / 1024:.2f} MB), {len(N.items)} sourced numbers")
    if size > MAX_BYTES:
        raise SystemExit("page is over 8 MB")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predict-e16", action="store_true")
    ap.add_argument("--tta-batch", type=int, default=4)
    a = ap.parse_args(argv)
    if a.predict_e16:
        return predict_e16(a.tta_batch)
    return build()


if __name__ == "__main__":
    sys.exit(main())
