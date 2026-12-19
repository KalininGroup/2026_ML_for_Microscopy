"""E15 (post hoc): tables from the E15 fractions, each next to the starter-only numbers; nothing is run on a GPU.

    .venv/Scripts/python.exe -I scripts/e15_summary.py

Choices fixed before the run: logs/e15_choices_before_run.md. Inputs: results/e15_e1/roi_results.csv,
results/e15_e12/heldout.csv, results/e15_other_sem/{roi_results.csv, fused_pairs.csv} (scripts/e15_evaluate.py)
and the starter-only results (results/e1_seeds012, results/other_sem, results/e12_seed_agreement_rule).
The E12 rule, its metrics and its τ sweep are imported from scripts/e12_seed_agreement_rule.py, not copied.
First check: the same driver, fed the starter-only inputs, must reproduce the saved starter-only E12 sweep.
Writes results/e15_e1/table.md, results/e15_other_sem/table.md, results/e15_e12/{main_fields_rows.csv,
other_sem_fast_bse_rows.csv, other_sem_single_step_rows.csv, sweep.csv, summary.md} and
results/e15_extra_images/{extra_images.csv, numbers.json}.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e15_extra_images as ex  # noqa: E402
from reliable_sem.benchmark import summarize  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e12 = _load_script("e12_seed_agreement_rule")

SEEDS = (0, 1, 2)
TAUS, NAMED = e12.TAUS, e12.NAMED_TAU
TOL = e12.TOLERANCE_PP
FAST, FUSED = e12.FAST, e12.FUSED
SEM_ORDER = e12.SEM_ORDER
SEEN = ("Helios G4 PFIB CXe", "Zeiss Gemini")
UNSEEN = ("VEGA3 XMH",)
VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
VIEW_NAME = {"bse_low": "fast BSE", "bse_high": "slow BSE", "se_low": "fast SE", "se_high": "slow SE"}
R = ROOT / "results"
E1_STARTER, E1_E15 = R / "e1_seeds012/roi_results.csv", R / "e15_e1/roi_results.csv"
OTHER_STARTER, OTHER_E15 = R / "other_sem/roi_results.csv", R / "e15_other_sem/roi_results.csv"
PAIRS_E15 = R / "e15_other_sem/fused_pairs.csv"
HELD_STARTER, HELD_E15 = R / "e3/heldout.csv", R / "e15_e12/heldout.csv"
E12_DIR, OUT_E12, OUT_MAIN = R / "e12_seed_agreement_rule", R / "e15_e12", R / "e15_extra_images"


def f2(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


# ---------------------------------------------------------------- E12 inputs from tables


def main_items(heldout: pd.DataFrame, costs: dict) -> list[dict]:
    """The 12 fields: per-seed fast and fused estimates (heldout.csv format, states bse_low and bse_low+bse_high)."""
    h = heldout[heldout.state.isin([FAST, FUSED])]
    items = []
    for roi, g in h.groupby("roi"):
        refs = set(g.reference_fraction)
        if len(refs) != 1:
            raise SystemExit(f"{roi}: references differ")
        fast = g[g.state == FAST].set_index("seed")
        fused = g[g.state == FUSED].set_index("seed")
        if sorted(fast.index) != list(SEEDS) or sorted(fused.index) != list(SEEDS):
            raise SystemExit(f"{roi}: seeds {sorted(fast.index)} / {sorted(fused.index)}")
        specimen, c_fast, c_slow = costs[roi]
        items.append({"specimen": specimen, "fold": f"outer_{specimen}", "roi": roi,
                      "fast": [float(fast.loc[s, "estimate"]) for s in SEEDS],
                      "fused": [float(fused.loc[s, "estimate"]) for s in SEEDS],
                      "fused_modes": [fused.loc[s, "mode"] for s in SEEDS], "reference": refs.pop(),
                      "cost_fast": c_fast, "cost_slow": c_slow})
    if len(items) != 12:
        raise SystemExit(f"expected 12 fields, got {len(items)}")
    return items


def other_images(other: pd.DataFrame) -> dict:
    out = {}
    for fid, g in other.groupby("file_id"):
        g = g.set_index("seed")
        if sorted(g.index) != list(SEEDS) or g.reference_fraction.nunique() != 1:
            raise SystemExit(f"file {fid}: seeds or references")
        meta = {k: g.loc[0, k] for k in ("sem", "detector", "dwell_cat", "specimen", "roi", "fold", "dwell_s",
                                         "crop_h", "crop_w")}
        out[int(fid)] = {"meta": meta, "fraction": [float(g.loc[s, "predicted_fraction"]) for s in SEEDS],
                         "reference": float(g.reference_fraction.iloc[0])}
    return out


def other_items(images: dict, fused: dict) -> list[dict]:
    """fused: (fast file id) -> {'slow': id, 'fused': [3], 'modes': [3]} (the 35 pairs)."""
    items = []
    for fid, im in sorted(images.items()):
        m = im["meta"]
        if not (m["detector"] == "BSE" and m["dwell_cat"] == "low"):
            continue
        px = int(m["crop_h"]) * int(m["crop_w"])
        p = fused.get(fid)
        c_slow = 0.0 if p is None else float(images[p["slow"]]["meta"]["dwell_s"]) * 1e6 * px
        items.append({"specimen": m["specimen"], "fold": m["fold"], "roi": m["roi"], "sem": m["sem"],
                      "item": f"{fid}" + (f"+{p['slow']}" if p else ""), "fast": im["fraction"],
                      "fused": p["fused"] if p else None, "fused_modes": p["modes"] if p else None,
                      "reference": im["reference"], "cost_fast": float(m["dwell_s"]) * 1e6 * px, "cost_slow": c_slow})
    return items


def pairs_e15(pairs: pd.DataFrame, images: dict) -> dict:
    out = {}
    for fid, g in pairs.groupby("fast_file_id"):
        g = g.set_index("seed")
        if sorted(g.index) != list(SEEDS) or g.slow_file_id.nunique() != 1:
            raise SystemExit(f"pair {fid}: seeds or partner")
        for s in SEEDS:  # the pair's fast fraction is the image's own fraction (same map)
            if float(g.loc[s, "fast_fraction"]) != images[int(fid)]["fraction"][s]:
                raise SystemExit(f"pair {fid} seed {s}: fast fraction differs from roi_results")
        out[int(fid)] = {"slow": int(g.slow_file_id.iloc[0]), "fused": [float(g.loc[s, "fused_fraction"]) for s in SEEDS],
                         "modes": [g.loc[s, "mode"] for s in SEEDS]}
    return out


def pairs_starter() -> dict:
    """Starter-only per-seed fused fractions as E12 saved them (for the reproduction check only)."""
    rows = pd.read_csv(E12_DIR / "other_sem_fast_bse_rows.csv")
    rows = rows[rows.tau_pp == TAUS[0]]
    out = {}
    for _, r in rows.iterrows():
        fast, _, slow = str(r["item"]).partition("+")
        out[int(fast)] = {"slow": int(slow), "fused": [float(r[f"fused_fraction_seed{s}"]) for s in SEEDS],
                          "modes": [r[f"fused_mode_seed{s}"] for s in SEEDS]}
    return out


def evaluate_rule(m_items, o_items, images) -> dict:
    main_rows = [r for t in TAUS for r in e12.apply_rule(m_items, t, "main")]
    other_rows = [r for t in TAUS for r in e12.apply_rule(o_items, t, "other_fast_bse")]
    sweep = []
    for t in TAUS:
        sweep.append({"set": "main", "group": "all", "tau_pp": t,
                      **e12.metrics([r for r in main_rows if r["tau_pp"] == t], "specimen")})
        sel = [r for r in other_rows if r["tau_pp"] == t]
        groups = {"all": sel, **{s: [r for r in sel if r["sem"] == s] for s in SEM_ORDER},
                  "seen (PFIB + Zeiss)": [r for r in sel if r["sem"] in SEEN],
                  "unseen (VEGA3)": [r for r in sel if r["sem"] in UNSEEN]}
        sweep += [{"set": "other_fast_bse", "group": g, "tau_pp": t, **e12.metrics(rs, "image")} for g, rs in groups.items()]
    single = [r for t in TAUS for r in e12.single_step_rows(images, t)]
    return {"main_rows": main_rows, "other_rows": other_rows, "sweep": pd.DataFrame(sweep), "single": single}


def reproduce_starter(costs: dict) -> int:
    """The driver on the starter-only inputs must give the saved starter-only E12 sweep exactly."""
    images = other_images(pd.read_csv(OTHER_STARTER))
    res = evaluate_rule(main_items(pd.read_csv(HELD_STARTER), costs), other_items(images, pairs_starter()), images)
    saved = pd.read_csv(E12_DIR / "sweep.csv")
    keys = ["wrong_accepts", "coverage", "mae_all_pp", "mae_accepted_pp", "raw_beam", "slow_scans", "near_misses",
            "accepted_step1", "accepted_step2", "abstained"]
    n = 0
    for _, s in saved[saved.set.isin(["main", "other_fast_bse"])].iterrows():
        got = res["sweep"][(res["sweep"].set == s.set) & (res["sweep"].group == s.group) & (res["sweep"].tau_pp == s.tau_pp)]
        if len(got) != 1:
            raise SystemExit(f"starter reproduction: no row for {s.set} {s.group} {s.tau_pp}")
        for k in keys:
            a, b = got.iloc[0][k], s[k]
            if not (np.isclose(float(a), float(b), rtol=0, atol=1e-9) if pd.notna(b) else pd.isna(a)):
                raise SystemExit(f"starter reproduction failed: {s.set} {s.group} τ {s.tau_pp} {k}: {a} != saved {b}")
            n += 1
    return n


def starter_e12_groups() -> pd.DataFrame:
    """Starter-only seen/unseen groups, from the saved E12 rows (E12 itself reported per instrument)."""
    rows = pd.read_csv(E12_DIR / "other_sem_fast_bse_rows.csv")
    out = []
    for t in TAUS:
        sel = rows[rows.tau_pp == t]
        for g, sems in (("seen (PFIB + Zeiss)", SEEN), ("unseen (VEGA3)", UNSEEN)):
            recs = [{"accepted": bool(r.accepted), "error_pp": float(r.error_pp), "stage": int(r.stage),
                     "slow_scan": bool(r.slow_scan), "cost_charged": float(r.cost_charged),
                     "cost_fast": float(r.cost_fast)} for r in sel[sel["sem"].isin(sems)].itertuples()]
            out.append({"set": "other_fast_bse", "group": g, "tau_pp": t, **e12.metrics(recs, "image")})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- E1 and other-microscope tables


def macro_mae(df: pd.DataFrame, key="error_pp") -> float:
    """Fields within a specimen, then specimens (the starter's summarize() for forced answers)."""
    rows = [{"policy": "p", "specimen": r.specimen, "error_pp": getattr(r, key), "iou": r.iou, "accepted": True,
             "cost_proxy": 0.0} for r in df.itertuples()]
    return summarize(rows, TOL)["p"]["mae_pp"] if key == "error_pp" else float(df.groupby("specimen")[key].mean().mean())


def macro_iou(df):
    rows = [{"policy": "p", "specimen": r.specimen, "error_pp": r.error_pp, "iou": r.iou, "accepted": True,
             "cost_proxy": 0.0} for r in df.itertuples()]
    return summarize(rows, TOL)["p"]["iou"]


def seeds_txt(vals) -> str:
    return f"{np.mean(vals):.2f} ({min(vals):.2f}-{max(vals):.2f})"


def e1_table(e15: pd.DataFrame, starter: pd.DataFrame) -> tuple[list[str], dict]:
    md = ["# E15 (post hoc): single-view error on the 12 held-out fields, trained with extra images", "",
          "Each view alone, outer models of seeds 0, 1, 2. MAE: |predicted − reference| area fraction (pp), mean over "
          "the fields of a specimen, then over specimens (the starter's `summarize()`); shown as mean over seeds "
          "(min-max). Within 5 pp: fields, three seeds pooled (of 36). Starter-only: `results/e1_seeds012` (trained on the "
          "48 starter images only, the comparison the challenge author asked for). E15: the same models' settings, trained "
          "with the fold's extra PFIB and Zeiss images as well (`logs/e15_choices_before_run.md`).", "",
          "| View | Starter-only MAE (pp) | E15 MAE (pp) | Starter-only within 5 pp | E15 within 5 pp | Starter-only IoU | E15 IoU | E15 mean signed (pp) |",
          "|---|---|---|---|---|---|---|---|"]
    nums = {}
    for v in VIEWS:
        a = starter[starter.view == v]
        b = e15[e15.view == v]
        ma = [macro_mae(a[a.seed == s]) for s in SEEDS]
        mb = [macro_mae(b[b.seed == s]) for s in SEEDS]
        ia = [macro_iou(a[a.seed == s]) for s in SEEDS]
        ib = [macro_iou(b[b.seed == s]) for s in SEEDS]
        sb = [macro_mae(b[b.seed == s], "signed_error_pp") for s in SEEDS]
        nums[v] = {"starter_mae": ma, "e15_mae": mb, "starter_within5": int((a.error_pp <= TOL).sum()),
                   "e15_within5": int((b.error_pp <= TOL).sum()), "starter_iou": ia, "e15_iou": ib, "e15_signed": sb}
        md.append(f"| {VIEW_NAME[v]} (`{v}`) | {seeds_txt(ma)} | {seeds_txt(mb)} | {nums[v]['starter_within5']}/36 | "
                  f"{nums[v]['e15_within5']}/36 | {np.mean(ia):.3f} | {np.mean(ib):.3f} | {np.mean(sb):+.2f} |")
    md += ["", "Per seed, fast BSE (pp): starter-only " + " / ".join(f"{x:.2f}" for x in nums["bse_low"]["starter_mae"])
           + "; E15 " + " / ".join(f"{x:.2f}" for x in nums["bse_low"]["e15_mae"]) + ".", "",
           "Per specimen, fast BSE, mean over seeds (pp):", "",
           "| Specimen | Starter-only | E15 |", "|---|---|---|"]
    for sp in ex.SPECIMENS:
        a = starter[(starter.view == FAST) & (starter.specimen == sp)].error_pp.mean()
        b = e15[(e15.view == FAST) & (e15.specimen == sp)].error_pp.mean()
        md.append(f"| {sp} | {a:.2f} | {b:.2f} |")
    md += ["", "Per field, fast BSE, signed error, mean over seeds (pp):", "",
           "| Field | Starter-only | E15 | E15 seed range (pp) |", "|---|---|---|---|"]
    for roi in sorted(e15.roi.unique()):
        a = starter[(starter.view == FAST) & (starter.roi == roi)]
        b = e15[(e15.view == FAST) & (e15.roi == roi)]
        md.append(f"| {roi} | {a.signed_error_pp.mean():+.2f} | {b.signed_error_pp.mean():+.2f} | "
                  f"{100 * (b.predicted_fraction.max() - b.predicted_fraction.min()):.2f} |")
    return md, nums


def other_table(e15: pd.DataFrame, starter: pd.DataFrame) -> tuple[list[str], dict]:
    md = ["# E15 (post hoc): other-microscope images, trained with extra images", "",
          "Each image predicted only by the three outer models (seeds 0-2) of the fold that held its specimen out; same "
          "crop and inference as `scripts/other_sem_eval.py`. MAE as there: per seed, mean over the regions of a "
          "specimen, then over specimens; mean over seeds (min-max). Within 5 pp: image × seed records, seeds pooled. "
          "Starter-only: `results/other_sem/roi_results.csv`.", "",
          "**Seen** = an instrument E15 trained on (PFIB, Zeiss; BSE and SE), but never on this specimen. "
          "**Unseen** = VEGA3 (never trained on) and InLens (no InLens image was trained on).", "",
          "| SEM | Detector | Dwell | E15 has seen | Images | Starter-only MAE (pp) | E15 MAE (pp) | Starter-only within 5 pp | E15 within 5 pp |",
          "|---|---|---|---|---|---|---|---|---|"]
    nums = {}

    def per_seed(df):
        return [float(df[df.seed == s].groupby("specimen").error_pp.mean().mean()) for s in SEEDS]

    for sem in SEM_ORDER:
        for det in ("BSE", "SE", "InLens"):
            for cat in ("low", "high"):
                a = starter[(starter["sem"] == sem) & (starter.detector == det) & (starter.dwell_cat == cat)]
                b = e15[(e15["sem"] == sem) & (e15.detector == det) & (e15.dwell_cat == cat)]
                if b.empty:
                    continue
                seen = sem in SEEN and det in ex.EXTRA_DETECTORS
                pa, pb = per_seed(a), per_seed(b)
                nums[f"{sem} {det} {cat}"] = {"starter": pa, "e15": pb}
                md.append(f"| {sem} | {det} | {'fast' if cat == 'low' else 'slow'} | {'yes' if seen else 'no'} | "
                          f"{b.file_id.nunique()} | {seeds_txt(pa)} | {seeds_txt(pb)} | "
                          f"{int((a.error_pp <= TOL).sum())}/{len(a)} | {int((b.error_pp <= TOL).sum())}/{len(b)} |")
    md += ["", "| Group | Images | Starter-only MAE (pp) | E15 MAE (pp) | Starter-only within 5 pp | E15 within 5 pp |",
           "|---|---|---|---|---|---|"]
    groups = {
        "fast BSE, PFIB + Zeiss (seen)": lambda d: d["sem"].isin(SEEN) & (d.detector == "BSE") & (d.dwell_cat == "low"),
        "fast BSE, VEGA3 (unseen)": lambda d: (d["sem"] == "VEGA3 XMH") & (d.detector == "BSE") & (d.dwell_cat == "low"),
        "all seen (PFIB + Zeiss, BSE + SE)": lambda d: d["sem"].isin(SEEN) & d.detector.isin(["BSE", "SE"]),
        "all VEGA3 (unseen)": lambda d: d["sem"] == "VEGA3 XMH",
        "all InLens (unseen detector)": lambda d: d.detector == "InLens",
        "all 189": lambda d: d.file_id > -1,
    }
    for g, fn in groups.items():
        a, b = starter[fn(starter)], e15[fn(e15)]
        pa, pb = per_seed(a), per_seed(b)
        nums[g] = {"starter": pa, "e15": pb, "starter_within": f"{int((a.error_pp <= TOL).sum())}/{len(a)}",
                   "e15_within": f"{int((b.error_pp <= TOL).sum())}/{len(b)}"}
        md.append(f"| {g} | {b.file_id.nunique()} | {seeds_txt(pa)} | {seeds_txt(pb)} | {nums[g]['starter_within']} | "
                  f"{nums[g]['e15_within']} |")
    return md, nums


# ---------------------------------------------------------------- E12 summary


def side_by_side(e15: pd.DataFrame, starter: pd.DataFrame, set_name: str, group: str) -> list[str]:
    md = ["| τ (pp) | Wrong accepts, starter-only / E15 | Coverage | Error, all (pp) | Error, accepted (pp) | "
          "Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |", "|---|---|---|---|---|---|---|---|"]
    a = starter[(starter.set == set_name) & (starter.group == group)].set_index("tau_pp")
    b = e15[(e15.set == set_name) & (e15.group == group)].set_index("tau_pp")
    for t in TAUS:
        tt = f"**{t:.1f}**" if t == NAMED else f"{t:.1f}"
        md.append(f"| {tt} | {int(a.loc[t, 'wrong_accepts'])} / {int(b.loc[t, 'wrong_accepts'])} | "
                  f"{a.loc[t, 'coverage']:.2f} / {b.loc[t, 'coverage']:.2f} | {f2(a.loc[t, 'mae_all_pp'])} / "
                  f"{f2(b.loc[t, 'mae_all_pp'])} | {f2(a.loc[t, 'mae_accepted_pp'])} / {f2(b.loc[t, 'mae_accepted_pp'])} | "
                  f"{a.loc[t, 'raw_beam']:.2f} / {b.loc[t, 'raw_beam']:.2f} | {int(a.loc[t, 'slow_scans'])} / "
                  f"{int(b.loc[t, 'slow_scans'])} | {int(a.loc[t, 'near_misses'])} / {int(b.loc[t, 'near_misses'])} |")
    return md


def write_short_summary(n: dict, lists: pd.DataFrame, starter_largest: float, res: dict, n_checked: int) -> None:
    """results/e15_extra_images/summary.md: short and plain, every number from `n` (numbers.json)."""
    e1, m, o = n["e1"], n["e12_main"], n["e12_other"]
    per_fold = lists.groupby("fold").size()
    largest = n["largest_accepted_main"]
    largest_txt = "n/a" if largest is None else f"{largest['error_pp']:.2f}"

    def row(label, key, fmt=lambda x: f"{x:.2f}", src=m):
        return f"| {label} | {fmt(src['starter'][key])} | {fmt(src['e15'][key])} |"

    def acc_txt(d):
        return f"{int(d['n_accepted'])}/{int(d['n'])}"

    near15 = [r for r in res["main_rows"] if r["tau_pp"] == NAMED and r["accepted"]
              and e12.NEAR_MISS_LOW_PP < r["error_pp"] <= TOL]
    wrong_o = [r for r in res["other_rows"] if r["tau_pp"] == NAMED and r["accepted"] and r["error_pp"] > TOL]
    md = ["# E15 (post hoc): outer segmenters trained with extra images from other microscopes", "",
          "> A boxed add-on. The results trained only on the 48 starter images stay the headline; they are the "
          "comparison the challenge author asked for. Choices fixed before the run: `logs/e15_choices_before_run.md`.", "",
          "## What changed", "",
          "- Nine outer models (3 folds × seeds 0, 1, 2), the same settings and 4000 steps as before. In every batch of 8, "
          "4 patches come from the starter images as before and 4 from the extra images.",
          f"- Extra images: Helios G4 PFIB CXe and Zeiss Gemini, BSE and SE, 10 kV, fast and slow dwell, of the fold's two "
          f"training specimens only: {int(per_fold['outer_AsCast'])} / {int(per_fold['outer_Q980_0h_WC'])} / "
          f"{int(per_fold['outer_Q980_9h_AC'])} images for outer_AsCast / outer_Q980_0h_WC / outer_Q980_9h_AC, "
          f"{lists.file_id.nunique()} different images in all. Never a view of the held-out specimen. VEGA3 and InLens "
          "were never trained on.",
          "- The full list, by fold: `extra_images.csv` here (and the file IDs in the choices note). The code refuses any "
          "view of the held-out specimen when it builds the list, when it loads an image and before it predicts.", "",
          "## Results: starter-only against E15", "",
          "| 12 held-out fields | Starter-only | E15 |", "|---|---|---|",
          f"| Fast BSE error, mean of 3 trainings (min-max), pp | {seeds_txt(e1['bse_low']['starter_mae'])} | "
          f"{seeds_txt(e1['bse_low']['e15_mae'])} |",
          f"| Slow BSE error, pp | {seeds_txt(e1['bse_high']['starter_mae'])} | {seeds_txt(e1['bse_high']['e15_mae'])} |",
          f"| Fast SE error, pp | {seeds_txt(e1['se_low']['starter_mae'])} | {seeds_txt(e1['se_low']['e15_mae'])} |",
          f"| Slow SE error, pp | {seeds_txt(e1['se_high']['starter_mae'])} | {seeds_txt(e1['se_high']['e15_mae'])} |",
          f"| E12 at τ = {NAMED} pp: wrong accepts | {int(m['starter']['wrong_accepts'])}/12 | {int(m['e15']['wrong_accepts'])}/12 |",
          f"| E12: accepted | {acc_txt(m['starter'])} | {acc_txt(m['e15'])} |",
          row("E12: error, all fields (pp)", "mae_all_pp"),
          row("E12: beam (× fast scan)", "raw_beam"),
          row("E12: slow scans", "slow_scans", lambda x: f"{int(x)}"),
          row("E12: near misses (accepted, 3-5 pp off)", "near_misses", lambda x: f"{int(x)}"),
          f"| E12: largest accepted error (pp) | {starter_largest:.2f} | {largest_txt} |", "",
          "| Other microscopes, 35 fast BSE images, E12 at τ = 2.5 pp | Starter-only | E15 |", "|---|---|---|"]
    for g, label in (("seen (PFIB + Zeiss)", "PFIB + Zeiss (24; seen by E15, new specimen)"),
                     ("unseen (VEGA3)", "VEGA3 (11; the only unseen instrument)"), ("all", "All 35")):
        d = o[g]
        md.append(f"| {label}: wrong accepts | {int(d['starter']['wrong_accepts'])} | {int(d['e15']['wrong_accepts'])} |")
        md.append(f"| {label}: accepted | {acc_txt(d['starter'])} | {acc_txt(d['e15'])} |")
        md.append(f"| {label}: error, all (pp) | {d['starter']['mae_all_pp']:.2f} | {d['e15']['mae_all_pp']:.2f} |")
    md += ["", f"E15 near misses at τ = {NAMED} pp: " + ("; ".join(f"{r['roi']} {r['signed_error_pp']:+.2f} pp" for r in near15)
                                                       or "none") + ".",
           f"E15 wrong accepts on the other microscopes at τ = {NAMED} pp: " + ("; ".join(
               f"files {r['item']} {r['sem']} {r['roi']} {r['signed_error_pp']:+.2f} pp" for r in wrong_o) or "none") + ".",
           "", "## Read with care", "",
           "- Post hoc: every starter-only result had been seen, including all errors on the other microscopes.",
           "- PFIB and Zeiss are no longer new instruments for E15, so their rows test a new specimen only. Only VEGA3 "
           "(11 fast BSE images) is still an unseen instrument.",
           "- Three specimens, 12 fields, and the other microscopes image the same 12 fields with the same label.", "",
           "## Checks", "",
           "- `starter_check.md`: the E15 evaluation code, run on a starter-only model, gives the saved starter-only fractions.",
           f"- The E12 driver, fed the starter-only inputs, reproduces all {n_checked} saved starter-only E12 sweep numbers.",
           "- `results/e15_e12/check.md`: a separate pandas script recomputes the E12 headline from the saved fractions.", "",
           "Tables: `results/e15_e1/table.md`, `results/e15_other_sem/table.md`, `results/e15_e12/summary.md`. Training "
           "log: `logs/e15_training_log.csv`."]
    (OUT_MAIN / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    for p in (E1_E15, HELD_E15, OTHER_E15, PAIRS_E15):
        if not p.exists():
            raise SystemExit(f"missing {p}: run scripts/e15_evaluate.py first")
    costs = e12.region_costs(Dataset(ROOT / "data/processed"))
    n_checked = reproduce_starter(costs)
    print(f"check passed: the driver reproduces {n_checked} saved starter-only E12 sweep numbers", flush=True)

    e1_md, e1_nums = e1_table(pd.read_csv(E1_E15), pd.read_csv(E1_STARTER).query("seed in @SEEDS"))
    (R / "e15_e1/table.md").write_text("\n".join(e1_md) + "\n", encoding="utf-8")
    other15, other0 = pd.read_csv(OTHER_E15), pd.read_csv(OTHER_STARTER)
    o_md, o_nums = other_table(other15, other0)
    (R / "e15_other_sem/table.md").write_text("\n".join(o_md) + "\n", encoding="utf-8")

    images = other_images(other15)
    if len(images) != 189:
        raise SystemExit(f"expected 189 images, got {len(images)}")
    m_items = main_items(pd.read_csv(HELD_E15), costs)
    o_items = other_items(images, pairs_e15(pd.read_csv(PAIRS_E15), images))
    if len(o_items) != 35 or any(it["fused"] is None for it in o_items):
        raise SystemExit("expected 35 fast BSE images, each with a slow partner")
    res = evaluate_rule(m_items, o_items, images)
    e12.write_csv(OUT_E12 / "main_fields_rows.csv", res["main_rows"], e12.ROW_FIELDS)
    e12.write_csv(OUT_E12 / "other_sem_fast_bse_rows.csv", res["other_rows"], e12.ROW_FIELDS)
    e12.write_csv(OUT_E12 / "other_sem_single_step_rows.csv", res["single"])
    sweep = res["sweep"]
    sweep.to_csv(OUT_E12 / "sweep.csv", index=False)
    starter_sweep = pd.concat([pd.read_csv(E12_DIR / "sweep.csv"), starter_e12_groups()], ignore_index=True)

    named_main = [r for r in res["main_rows"] if r["tau_pp"] == NAMED]
    starter_main = pd.read_csv(E12_DIR / "main_fields_rows.csv").query("tau_pp == @NAMED").set_index("roi")
    m_named = sweep[(sweep.set == "main") & (sweep.tau_pp == NAMED)].iloc[0]
    acc = [r for r in named_main if r["accepted"]]
    largest = max(acc, key=lambda r: r["error_pp"]) if acc else None
    md = ["# E15 (post hoc): the E12 seed-agreement rule on models trained with extra images", "",
          "Choices fixed before the run: `logs/e15_choices_before_run.md`. Same rule and τ sweep as E12 "
          "(`results/e12_seed_agreement_rule/summary.md`), imported from `scripts/e12_seed_agreement_rule.py`; only the "
          "nine outer models differ (trained with the fold's extra PFIB and Zeiss images, never a view of the held-out "
          "specimen). Every cell shows **starter-only / E15**. The starter-only numbers stay the headline.", "",
          f"Check before any E15 number was tabulated: this driver, fed the starter-only inputs, reproduced all "
          f"{n_checked} saved starter-only E12 sweep numbers (12 fields and other microscopes).", "",
          "## 12 held-out fields: τ sweep", "", *side_by_side(sweep, starter_sweep, "main", "all"), "",
          f"At τ = {NAMED} pp, E15: {int(m_named.wrong_accepts)} wrong accepts, coverage {m_named.coverage:.2f}, error "
          f"{m_named.mae_all_pp:.2f} pp (all fields), raw beam {m_named.raw_beam:.2f} x fast, {int(m_named.slow_scans)} slow "
          f"scan{'' if int(m_named.slow_scans) == 1 else 's'}. Largest accepted error: " + (f"{largest['error_pp']:.2f} pp ({largest['roi']}, "
                                                f"{'fast' if largest['stage'] == 1 else 'after slow'})" if largest else "none")
          + ".", "", f"## 12 held-out fields, per field, τ = {NAMED} pp", "",
          "| Field | Fast range (pp), starter-only / E15 | Decision, starter-only / E15 | Final error (pp), starter-only / E15 |",
          "|---|---|---|---|"]
    for r in named_main:
        s = starter_main.loc[r["roi"]]
        md.append(f"| {r['roi']} | {s.fast_range_pp:.2f} / {r['fast_range_pp']:.2f} | {s.decision} / {r['decision']} | "
                  f"{s.signed_error_pp:+.2f} / {r['signed_error_pp']:+.2f} |")
    md += ["", "Near misses (accepted, 3-5 pp off), E15:"]
    for t in TAUS:
        near = [r for r in res["main_rows"] if r["tau_pp"] == t and r["accepted"] and e12.NEAR_MISS_LOW_PP < r["error_pp"] <= TOL]
        md.append(f"- τ = {t:.1f}: " + ("; ".join(f"{r['roi']} {r['signed_error_pp']:+.2f} pp "
                                                  f"({'fast' if r['stage'] == 1 else 'after slow'})" for r in near) or "none"))
    md += ["", "## Other microscopes: fast BSE images, two-step rule (35 images)", "",
           "Plain mean over images, as E12. PFIB and Zeiss are no longer new instruments for E15 (seen on the training "
           "specimens); each image is still of a specimen its models never saw. **VEGA3 is the only unseen instrument.**", "",
           "All 35:", "", *side_by_side(sweep, starter_sweep, "other_fast_bse", "all"), "",
           "VEGA3 only (11 images, unseen instrument):", "",
           *side_by_side(sweep, starter_sweep, "other_fast_bse", "unseen (VEGA3)"), "",
           "PFIB + Zeiss (24 images, seen instruments, new specimen):", "",
           *side_by_side(sweep, starter_sweep, "other_fast_bse", "seen (PFIB + Zeiss)"), "",
           f"Per instrument, τ = {NAMED} pp (starter-only / E15):", "",
           "| Instrument | Images | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam | Slow scans |",
           "|---|---|---|---|---|---|---|---|"]
    for sem in SEM_ORDER:
        a = starter_sweep[(starter_sweep.set == "other_fast_bse") & (starter_sweep.group == sem) & (starter_sweep.tau_pp == NAMED)].iloc[0]
        b = sweep[(sweep.set == "other_fast_bse") & (sweep.group == sem) & (sweep.tau_pp == NAMED)].iloc[0]
        md.append(f"| {sem}{' (unseen)' if sem in UNSEEN else ''} | {int(b.n)} | {int(a.wrong_accepts)} / {int(b.wrong_accepts)} | "
                  f"{a.coverage:.2f} / {b.coverage:.2f} | {a.mae_all_pp:.2f} / {b.mae_all_pp:.2f} | "
                  f"{f2(a.mae_accepted_pp)} / {f2(b.mae_accepted_pp)} | {a.raw_beam:.2f} / {b.raw_beam:.2f} | "
                  f"{int(a.slow_scans)} / {int(b.slow_scans)} |")
    md += ["", "E15 wrong accepts on the fast BSE images, every τ:"]
    for t in TAUS:
        wrong = [r for r in res["other_rows"] if r["tau_pp"] == t and r["accepted"] and r["error_pp"] > TOL]
        md.append(f"- τ = {t:.1f}: " + ("; ".join(
            f"files {r['item']} {r['sem']} {r['roi']} {r['signed_error_pp']:+.2f} pp "
            f"({'fast' if r['stage'] == 1 else 'after slow'})" for r in wrong) or "none"))
    acc_o = [r for r in res["other_rows"] if r["tau_pp"] == NAMED and r["accepted"]]
    if acc_o:
        lo = max(acc_o, key=lambda r: r["error_pp"])
        md.append(f"\nLargest accepted error on the fast BSE images at τ = {NAMED} pp: {lo['error_pp']:.2f} pp (files "
                  f"{lo['item']}, {lo['sem']}, {lo['roi']}).")
    groups = {"fast BSE (35)": lambda r: r["detector"] == "BSE" and r["dwell_cat"] == "low",
              "fast BSE, VEGA3 (11)": lambda r: r["detector"] == "BSE" and r["dwell_cat"] == "low" and r["sem"] in UNSEEN,
              "all BSE, fast and slow (71)": lambda r: r["detector"] == "BSE",
              "all detectors (189)": lambda r: True}
    md += ["", "## Other microscopes: each image on its own, step 1 only (E15)", "",
           "| τ (pp) | Set | Images | Outside 5 pp | Accepted within | Wrong accepts | Not accepted within | Not accepted outside | Coverage |",
           "|---|---|---|---|---|---|---|---|---|"]
    for t in TAUS:
        for g, fn in groups.items():
            c = e12.single_step_counts([r for r in res["single"] if r["tau_pp"] == t and fn(r)])
            md.append(f"| {t:.1f} | {g} | {c['n']} | {c['outside']} | {c['acc_within']} | {c['wrong_accepts']} | "
                      f"{c['rej_within']} | {c['rej_outside']} | {c['coverage']:.2f} |")
    md += ["", "Not rerun: E12's inner cross-fit rows (they use inner models; E15 trains none).", "",
           "## Files", "",
           "- `heldout.csv`: per seed, the fast and fused estimates of the 12 fields (the E15 equivalent of "
           "`results/e3/heldout.csv`, which is not touched).",
           "- `main_fields_rows.csv`, `other_sem_fast_bse_rows.csv`, `other_sem_single_step_rows.csv`, `sweep.csv`: as in E12.",
           "- `check.md`: the separate pandas recomputation of the headline (`scripts/e15_check.py`).", "", "---",
           f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by `scripts/e15_summary.py`."]
    (OUT_E12 / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # extra-image list and the headline numbers for the short summary
    OUT_MAIN.mkdir(parents=True, exist_ok=True)
    lists = []
    for sp in ex.SPECIMENS:
        sel = ex.select_extra(f"outer_{sp}")
        lists += [{"fold": f"outer_{sp}", "held_out_specimen": sp, "file_id": int(r.file_id), "roi": r.roi,
                   "specimen": r.specimen, "sem": r["sem"], "detector": r.detector, "dwell_cat": r.dwell_cat,
                   "dwell_s": r.dwell_s, "voltage": int(r.voltage)} for _, r in sel.iterrows()]
    pd.DataFrame(lists).to_csv(OUT_MAIN / "extra_images.csv", index=False)
    pick = lambda df, s, g, t=NAMED: df[(df.set == s) & (df.group == g) & (df.tau_pp == t)].iloc[0].to_dict()  # noqa: E731
    numbers = {"e1": e1_nums, "other": o_nums,
               "e12_main": {"starter": pick(starter_sweep, "main", "all"), "e15": pick(sweep, "main", "all")},
               "e12_other": {g: {"starter": pick(starter_sweep, "other_fast_bse", g), "e15": pick(sweep, "other_fast_bse", g)}
                             for g in ("all", "seen (PFIB + Zeiss)", "unseen (VEGA3)", *SEM_ORDER)},
               "largest_accepted_main": None if largest is None else {k: largest[k] for k in ("roi", "error_pp", "stage")},
               "starter_reproduction_numbers_checked": n_checked}
    (OUT_MAIN / "numbers.json").write_text(json.dumps(numbers, indent=2, default=float) + "\n", encoding="utf-8")
    starter_rows = pd.read_csv(E12_DIR / "main_fields_rows.csv").query("tau_pp == @NAMED and accepted")
    write_short_summary(numbers, pd.DataFrame(lists), float(starter_rows.error_pp.max()), res, n_checked)
    sys.stdout.reconfigure(errors="replace")
    print("\n".join(md[:40]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
