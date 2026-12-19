"""E23: the same rule and the same 2.5-point limit on freshly trained models (seeds 3, 4, 5).

    .venv/Scripts/python.exe -I scripts/e23_fresh_models.py --old-only   # reproduce E12 with seeds 0-2, then stop
    .venv/Scripts/python.exe -I scripts/e23_fresh_models.py              # the evaluation (needs all nine new models)
    .venv/Scripts/python.exe -I scripts/e23_verify.py                    # independent recomputation

Design fixed before any new model was trained: logs/e23_choices_before_run.md. Nothing is fitted and no limit is
changed: the rule is src/ours/agreement.py (decide, limit NAMED_TAU = 2.5 points) and the scoring is that of
scripts/e12_seed_agreement_rule.py (metrics: fields within a specimen, then specimens, on the 12 held-out fields;
plain image mean on the other microscopes), both imported, not copied.

Inputs. 12 held-out fields: per seed 0-5 the fast fraction and the fused fast+slow fraction from the cached maps
cache/probs/outer_<S>/seed<k>/ (ours.agreement.fast_fraction / fused_fraction, as E12); for seeds 0-2 they must
equal results/e3/heldout.csv exactly. Other microscopes (35 fast BSE images with their slow partners): seeds 0-2
from E12's stored rows, seeds 3-5 from results/e23_fresh_models/other_sem_seeds345.csv
(scripts/e23_other_sem_predict.py). Before anything about the new models is computed, the script must reproduce
E12's headline with seeds 0-2 and E12's stored decisions at every limit; otherwise it stops with an error.

Then: the fresh trio (3, 4, 5) at 2.5 against the old trio (0, 1, 2); the sweep 1 to 4 points (information);
always fast / always slow with the same three-model mean; all 20 trios of seeds 0-5 at 2.5; the three
predictions and the verdict of the fixed reading, computed here. Writes results/e23_fresh_models/ (row CSVs,
trios.csv, sweep.csv, summary.json, summary.md, fig_e23_spread_vs_error.png).

Privacy rule for summary.md: E22 asks a person to mark the images the rule left unanswered without seeing any
model number or label. So summary.md gives only totals for the other-microscope images that E12 or the fresh trio
left unanswered; per-image rows stay in the CSVs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import importlib.util
import json
import statistics
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ours.agreement import (  # noqa: E402  (the rule itself, unchanged)
    FAST, FUSED, NAMED_TAU, SLOW, charged, decide, fast_fraction, fused_fraction, mean3)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e12 = _load_script("e12_seed_agreement_rule")  # metrics, region_costs, read_csv, write_csv, TAUS, TOLERANCE_PP

TAU = NAMED_TAU  # 2.5 points, unchanged
TAUS = e12.TAUS  # 1.0 .. 4.0, for information
TOL = e12.TOLERANCE_PP  # 5 points
ALL_SEEDS = (0, 1, 2, 3, 4, 5)
OLD, FRESH = (0, 1, 2), (3, 4, 5)
TRIOS = tuple(combinations(ALL_SEEDS, 3))  # 20
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
SHELL_FIELDS = ("Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella")  # the two 9 h Overviews
OLD_SLOW_FIELDS = ("AsCast_Detail_Nital", "AsCast_Overview_Nital", "Q980_9h_AC_Detail_Nital")  # prediction 2
SETS = ("main", "other")
SET_NAME = {"main": "12 held-out fields", "other": "35 fast BSE images, other microscopes"}
WEIGHTING = {"main": "specimen", "other": "image"}
# E12's headline (results/e12_seed_agreement_rule/summary.md): wrong accepts, answered, images, mean error of the
# answered readings (points, 2 decimals), beam (x fast scan, 2 decimals)
EXPECTED_E12 = {"main": (0, 12, 12, 1.97, 7.25), "other": (0, 27, 35, 2.03, 7.21)}

DATA = ROOT / "data/processed"
CACHE = ROOT / "cache/probs"
RUNS = ROOT / "runs"
E3_HELDOUT = ROOT / "results/e3/heldout.csv"
E12_DIR = ROOT / "results/e12_seed_agreement_rule"
OUT = ROOT / "results/e23_fresh_models"
FRESH_OTHER_CSV = OUT / "other_sem_seeds345.csv"
FIG_NAME = "fig_e23_spread_vs_error.png"


class ReproductionError(SystemExit):
    """E12 is not reproduced with seeds 0-2: nothing about the new models may be computed."""


# ---------------------------------------------------------------- small helpers


def label(trio) -> str:
    return "-".join(str(s) for s in trio)


def kind(trio) -> str:
    return "old" if tuple(trio) == OLD else "fresh" if tuple(trio) == FRESH else "mixed"


@functools.lru_cache(maxsize=None)
def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def f2(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


# ---------------------------------------------------------------- inputs


def load_main_items(seeds, cache_root=CACHE, runs_root=RUNS, e3_heldout=E3_HELDOUT, data=DATA) -> list[dict]:
    """The 12 held-out fields with per-seed fast and fused fractions computed from the cached maps."""
    from reliable_sem.core import Dataset

    costs = e12.region_costs(Dataset(data))
    e3 = {}
    refs = {}
    for r in e12.read_csv(e3_heldout):
        if r["state"] in (FAST, FUSED):
            e3[(r["roi"], r["state"], int(r["seed"]))] = (float(r["estimate"]), r["mode"])
            refs.setdefault(r["roi"], set()).add(float(r["reference_fraction"]))
    items = {}
    for specimen in SPECIMENS:
        fold = f"outer_{specimen}"
        for seed in seeds:
            d = cache_root / fold / f"seed{seed}"
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            final = runs_root / fold / f"seed{seed}" / "final.pt"
            if meta["fold"] != fold or meta["seed"] != seed or meta["checkpoint_sha256"] != sha(final):
                raise SystemExit(f"{d}: cache not written by {final}")
            if len(meta["predict_rois"]) != 4:
                raise SystemExit(f"{d}: {len(meta['predict_rois'])} fields")
            for roi in meta["predict_rois"]:
                fast_map = np.load(d / f"{roi}__{FAST}.npy", allow_pickle=False)
                slow_map = np.load(d / f"{roi}__{SLOW}.npy", allow_pickle=False)
                fa, _ = fast_fraction(fast_map)
                fu, mode = fused_fraction(fast_map, slow_map)
                if fa != meta["entries"][f"{roi}__{FAST}"]["fraction_p50"]:
                    raise SystemExit(f"{d} {roi}: fast fraction {fa} != meta.json")
                if seed in OLD and ((fa, "single") != e3[(roi, FAST, seed)] or (fu, mode) != e3[(roi, FUSED, seed)]):
                    raise SystemExit(f"{roi} seed {seed}: ({fa}, {fu}, {mode}) differs from {e3_heldout}")
                if len(refs.get(roi, ())) != 1:
                    raise SystemExit(f"{roi}: no single reference fraction in {e3_heldout}")
                sp, c_fast, c_slow = costs[roi]
                it = items.setdefault(roi, {
                    "set": "main", "specimen": sp, "fold": fold, "roi": roi, "item": roi, "sem": "Helios NanoLab",
                    "reference": next(iter(refs[roi])), "cost_fast": c_fast, "cost_slow": c_slow,
                    "fast": {}, "fused": {}, "modes": {}})
                it["fast"][seed], it["fused"][seed], it["modes"][seed] = fa, fu, mode
    if len(items) != 12:
        raise SystemExit(f"expected 12 held-out fields, got {len(items)}")
    return [items[k] for k in sorted(items)]


def load_other_items(fresh_csv=None, e12_rows=E12_DIR / "other_sem_fast_bse_rows.csv", runs_root=RUNS,
                     check_checkpoints=True) -> list[dict]:
    """The 35 fast BSE images: seeds 0-2 as E12 stored them; seeds 3-5 from the E23 prediction CSV if given."""
    items = {}
    for r in e12.read_csv(e12_rows):
        if float(r["tau_pp"]) != TAU:
            continue
        items[r["item"]] = {
            "set": "other", "specimen": r["specimen"], "fold": r["fold"], "roi": r["roi"], "item": r["item"],
            "sem": r["sem"], "reference": float(r["reference_fraction"]), "cost_fast": float(r["cost_fast"]),
            "cost_slow": float(r["cost_slow"]), "e12_decision": r["decision"],
            "fast": {s: float(r[f"fast_fraction_seed{s}"]) for s in OLD},
            "fused": {s: float(r[f"fused_fraction_seed{s}"]) for s in OLD},
            "modes": {s: r[f"fused_mode_seed{s}"] for s in OLD}}
    if len(items) != 35:
        raise SystemExit(f"expected 35 fast BSE images in {e12_rows}, got {len(items)}")
    if fresh_csv is None:
        return [items[k] for k in sorted(items, key=lambda k: int(k.split("+")[0]))]
    shas = {}
    for r in e12.read_csv(fresh_csv):
        it, seed = items.get(r["item"]), int(r["seed"])
        if it is None or seed not in FRESH or seed in it["fast"]:
            raise SystemExit(f"{fresh_csv}: unexpected row {r['item']} seed {seed}")
        if (r["fold"], r["roi"], r["sem"]) != (it["fold"], it["roi"], it["sem"]):
            raise SystemExit(f"{fresh_csv}: {r['item']} is not the E12 pair")
        if abs(float(r["reference_fraction"]) - it["reference"]) > 1e-12:
            raise SystemExit(f"{fresh_csv}: {r['item']} reference fraction differs from E12")
        for k in ("cost_fast", "cost_slow"):
            if abs(float(r[k]) - it[k]) > 1e-9 * it[k]:
                raise SystemExit(f"{fresh_csv}: {r['item']} {k} differs from E12")
        it["fast"][seed], it["fused"][seed] = float(r["fast_fraction"]), float(r["fused_fraction"])
        it["modes"][seed] = r["fused_mode"]
        shas.setdefault((r["fold"], seed), set()).add(r["checkpoint_sha256"])
    for it in items.values():
        if sorted(it["fast"]) != list(ALL_SEEDS):
            raise SystemExit(f"{fresh_csv}: {it['item']} has seeds {sorted(it['fast'])}")
    if check_checkpoints:
        for (fold, seed), s in shas.items():
            if s != {sha(runs_root / fold / f"seed{seed}" / "final.pt")}:
                raise SystemExit(f"{fresh_csv}: {fold} seed {seed} was predicted with another checkpoint")
    return [items[k] for k in sorted(items, key=lambda k: int(k.split("+")[0]))]


# ---------------------------------------------------------------- the rule applied to a trio


def apply_trio(items: list[dict], trio, tau: float) -> list[dict]:
    """One scored row per item: the E12 rule (ours.agreement.decide) with the trio's three models."""
    rows = []
    for it in items:
        fast = [it["fast"][s] for s in trio]
        fused = [it["fused"][s] for s in trio] if it["fused"] else None
        d = decide(fast, fused, tau)
        est = d["final_estimate"]
        rows.append({
            "set": it["set"], "trio": label(trio), "trio_kind": kind(trio), "tau_pp": tau,
            "specimen": it["specimen"], "fold": it["fold"], "roi": it["roi"], "item": it["item"], "sem": it["sem"],
            "shell_field": it["roi"] in SHELL_FIELDS,
            **{f"fast_fraction_{i + 1}": v for i, v in enumerate(fast)},
            **{f"fused_fraction_{i + 1}": v for i, v in enumerate(fused or [None] * 3)},
            "fast_estimate": d["fast_estimate"], "fast_range_pp": d["fast_range_pp"],
            "fast_signed_error_pp": (d["fast_estimate"] - it["reference"]) * 100,
            "fused_estimate": d["fused_estimate"], "fused_range_pp": d["fused_range_pp"],
            "decision": d["decision"], "stage": d["stage"], "accepted": d["accepted"], "slow_scan": d["slow_scan"],
            "final_estimate": est, "reference_fraction": it["reference"],
            "error_pp": abs(est - it["reference"]) * 100, "signed_error_pp": (est - it["reference"]) * 100,
            "cost_fast": it["cost_fast"], "cost_slow": it["cost_slow"],
            "cost_charged": charged(it["cost_fast"], it["cost_slow"], d["slow_scan"]),
        })
    return rows


def wrong(rows) -> list[dict]:
    return [r for r in rows if r["accepted"] and r["error_pp"] > TOL]


def score(rows: list[dict], set_name: str) -> dict:
    """E12's metrics (its weighting for the set) plus the largest accepted error and where wrong accepts fall."""
    m = e12.metrics(rows, WEIGHTING[set_name])
    acc = sorted((r for r in rows if r["accepted"]), key=lambda r: r["error_pp"])
    m["largest_accepted_pp"] = acc[-1]["error_pp"] if acc else None
    m["largest_accepted_item"] = acc[-1]["item"] if acc else None
    m["wrong_items"] = [r["item"] for r in wrong(rows)]
    m["wrong_rois"] = [r["roi"] for r in wrong(rows)]
    return m


def headline(m: dict) -> tuple:
    return (m["wrong_accepts"], m["n_accepted"], m["n"], round(m["mae_accepted_pp"], 2), round(m["raw_beam"], 2))


def always(items: list[dict], trio, slow: bool, set_name: str) -> dict:
    """Always fast (or always slow, fused) with the same three-model mean; every item answered."""
    rows = []
    for it in items:
        est = mean3([(it["fused"] if slow else it["fast"])[s] for s in trio])
        rows.append({"specimen": it["specimen"], "accepted": True, "error_pp": abs(est - it["reference"]) * 100,
                     "cost_fast": it["cost_fast"], "cost_charged": charged(it["cost_fast"], it["cost_slow"], slow),
                     "slow_scan": slow, "stage": 2 if slow else 1, "item": it["item"], "roi": it["roi"]})
    return score(rows, set_name)


# ---------------------------------------------------------------- guards


def reproduction_guard(old_scores: dict) -> list[str]:
    """E12's headline with seeds 0-2, or stop."""
    out = []
    for s in SETS:
        got = headline(old_scores[s])
        if got != EXPECTED_E12[s]:
            raise ReproductionError(f"E12 not reproduced on the {SET_NAME[s]}: got (wrong, answered, n, error, "
                                    f"beam) {got}, E12 reported {EXPECTED_E12[s]}. Stopping.")
        out.append(f"{SET_NAME[s]}: {got[0]} wrong accepts, {got[1]}/{got[2]} answered, mean error {got[3]:.2f} "
                   f"points, beam {got[4]:.2f}x")
    return out


def check_against_e12_rows(main_items, other_items) -> int:
    """Decisions and final estimates of seeds 0-2 equal E12's stored rows at every limit of its sweep."""
    n = 0
    for set_name, items, path in (("main", main_items, E12_DIR / "main_fields_rows.csv"),
                                  ("other", other_items, E12_DIR / "other_sem_fast_bse_rows.csv")):
        stored = {(r["item"], float(r["tau_pp"])): r for r in e12.read_csv(path)}
        for tau in TAUS:
            for r in apply_trio(items, OLD, tau):
                s = stored[(r["item"], tau)]
                if s["decision"] != r["decision"] or float(s["final_estimate"]) != r["final_estimate"]:
                    raise ReproductionError(f"{set_name} {r['item']} tau {tau}: {r['decision']} "
                                            f"{r['final_estimate']} != E12 {s['decision']} {s['final_estimate']}")
                n += 1
    return n


# ---------------------------------------------------------------- 20 trios, predictions, verdict


def trio_table(items_by_set: dict) -> tuple[list[dict], dict]:
    """Per trio and set at the limit: scores; also all rows, keyed (trio, set)."""
    table, rows = [], {}
    for trio in TRIOS:
        for s in SETS:
            rs = apply_trio(items_by_set[s], trio, TAU)
            rows[(trio, s)] = rs
            m = score(rs, s)
            table.append({"trio": label(trio), "trio_kind": kind(trio), "set": s, **{
                k: m[k] for k in ("n", "n_accepted", "coverage", "wrong_accepts", "mae_accepted_pp", "mae_all_pp",
                                  "raw_beam", "slow_scans", "accepted_step1", "accepted_step2", "abstained",
                                  "largest_accepted_pp", "largest_accepted_item")},
                "wrong_items": ";".join(m["wrong_items"]), "wrong_rois": ";".join(m["wrong_rois"])})
    return table, rows


def trio_counts(table: list[dict], set_name: str) -> dict:
    w = [t["wrong_accepts"] for t in table if t["set"] == set_name]
    return {"0": sum(x == 0 for x in w), "1": sum(x == 1 for x in w), "2+": sum(x >= 2 for x in w)}


def slow_counts(rows_by: dict, set_name: str = "main") -> Counter:
    """For each item: in how many trios it is sent to the slow scan."""
    c = Counter()
    for (trio, s), rs in rows_by.items():
        if s == set_name:
            for r in rs:
                c[r["item"]] += bool(r["slow_scan"])
    return c


def spread(values) -> tuple:
    v = [x for x in values if x is not None]
    return (min(v), statistics.median(v), max(v)) if v else (None, None, None)


def evaluate_predictions(rows_by: dict) -> list[dict]:
    """The three predictions of logs/e23_choices_before_run.md, each true or false, from the rows at 2.5."""
    main_wrong = [r for (t, s), rs in rows_by.items() if s == "main" for r in wrong(rs)]
    on_shell = [r for r in main_wrong if r["roi"] in SHELL_FIELDS]
    trios_on_shell = sorted({r["trio"] for r in on_shell})
    sc = slow_counts(rows_by, "main")
    fields = sorted({r["item"] for (t, s), rs in rows_by.items() if s == "main" for r in rs})
    others = [f for f in fields if f not in OLD_SLOW_FIELDS]
    p2 = min(sc[f] for f in OLD_SLOW_FIELDS) > max(sc[f] for f in others)
    fresh_other = rows_by[(FRESH, "other")]
    p3_bad = [r for r in fresh_other if r["accepted"] and r["stage"] == 1 and r["error_pp"] > TOL]
    n_trios = len({t for t, s in rows_by})
    return [
        {"id": "1a", "prediction": "Wrong accepts on the 12 fields, if any, fall only on the two 9 h Overviews.",
         "holds": len(on_shell) == len(main_wrong),
         "evidence": f"{len(main_wrong)} wrong accepts over the {n_trios} trios, {len(on_shell)} of them on the two "
                     f"9 h Overviews"},
        {"id": "1b", "prediction": "Some trios make a wrong accept there.",
         "holds": bool(trios_on_shell),
         "evidence": f"{len(trios_on_shell)} of {n_trios} trios"
                     + (f" ({', '.join(trios_on_shell)})" if trios_on_shell else "")},
        {"id": "2", "prediction": "The three fields that needed the slow scan with seeds 0-2 are again the ones most "
                                  "often sent to it.",
         "holds": bool(p2),
         "evidence": f"those three: {', '.join(f'{sc[f]}' for f in OLD_SLOW_FIELDS)} of {n_trios} trios; the most "
                     f"for any other field: {max(sc[f] for f in others)}"},
        {"id": "3", "prediction": "The fresh trio accepts no bad fast scan from another microscope from the fast scan.",
         "holds": not p3_bad,
         "evidence": f"{len(p3_bad)} fast-scan accepts more than 5 points off"},
    ]


VERDICTS = ("Holds up", "Holds up except where explained", "Fails")


def verdict(fresh_main_rows: list[dict], fresh_other_rows: list[dict]) -> tuple[str, str]:
    """The reading fixed before training, applied to the fresh trio's wrong accepts on both sets."""
    w = wrong(fresh_main_rows) + wrong(fresh_other_rows)
    if not w:
        return VERDICTS[0], "the fresh trio makes no wrong accept on either set."
    off_shell = [r for r in w if r["roi"] not in SHELL_FIELDS]
    n = f"{len(w)} wrong accept{'s' if len(w) > 1 else ''}"
    if not off_shell:
        return VERDICTS[1], (f"the fresh trio makes {n}, all on images of the two 9 h Overviews (the light shell "
                             "the training metal does not have).")
    where = "it is" if len(w) == 1 else f"{len(off_shell)} of them are"
    return VERDICTS[2], f"the fresh trio makes {n}; {where} on fields other than the two 9 h Overviews."


# ---------------------------------------------------------------- figure


def figure(old_main: list[dict], fresh_main: list[dict], path: Path) -> None:
    """Spread of the three models on the fast scan against the error of the fast reading (the accepted reading
    left of the limit), 12 held-out fields, old trio against fresh trio."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, ax = plt.subplots(figsize=(3.6, 3.3), dpi=250)
    pts = [(r["fast_range_pp"], abs(r["fast_signed_error_pp"])) for r in old_main + fresh_main]
    xmax = max(8.0, 1.08 * max(p[0] for p in pts))
    ymax = max(8.0, 1.10 * max(p[1] for p in pts))
    ax.add_patch(plt.Rectangle((0, TOL), TAU, ymax - TOL, facecolor="#ececec", edgecolor="none", zorder=0))
    ax.text(TAU / 2, ymax * 0.97, "wrong\naccept", ha="center", va="top", fontsize=6.5, color="#666666")
    ax.axvline(TAU, color="#444444", lw=0.9, ls="--", zorder=1)
    ax.axhline(TOL, color="#444444", lw=0.9, ls=":", zorder=1)
    ax.text(TAU + 0.12, ymax * 0.97, "limit 2.5:\nright of it the\nslow scan is taken", ha="left", va="top",
            fontsize=6.5, color="#444444")
    ax.text(xmax * 0.98, TOL + 0.12, "5-point tolerance", ha="right", va="bottom", fontsize=6.5, color="#444444")
    for rows, name, colour, marker in ((old_main, "old models (seeds 0-2)", "#257de0", "o"),
                                       (fresh_main, "fresh models (seeds 3-5)", "#f47230", "^")):
        x = [r["fast_range_pp"] for r in rows]
        y = [abs(r["fast_signed_error_pp"]) for r in rows]
        ax.scatter(x, y, s=26, marker=marker, color=colour, edgecolor="white", linewidth=0.6, zorder=3, label=name)
    shell = [r for r in old_main + fresh_main if r["shell_field"]]
    ax.scatter([r["fast_range_pp"] for r in shell], [abs(r["fast_signed_error_pp"]) for r in shell], s=95,
               marker="o", facecolor="none", edgecolor="#191919", linewidth=0.9, zorder=4,
               label="9 h Overview (shell)")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("spread of the three models on the fast scan (points)")
    ax.set_ylabel("error of the fast reading (points)")
    ax.set_title("12 held-out fields: old and fresh models, same rule", fontsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, frameon=False, fontsize=6.5,
              handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)
    if path.stat().st_size > 300_000:
        raise SystemExit(f"{path}: {path.stat().st_size} bytes, more than 300 KB")


# ---------------------------------------------------------------- summary


def largest(m: dict, sensitive=frozenset()) -> str:
    """The largest accepted error, unless it belongs to an image held back for E22's blind count."""
    return "held back (E22 image)" if m["largest_accepted_item"] in sensitive else f2(m["largest_accepted_pp"])


def score_line(name: str, m: dict, sensitive=frozenset()) -> str:
    return (f"| {name} | {m['wrong_accepts']} | {m['n_accepted']}/{m['n']} | {f2(m['mae_accepted_pp'])} | "
            f"{f2(m['mae_all_pp'])} | {largest(m, sensitive)} | {m['raw_beam']:.2f} | {m['slow_scans']} |")


def describe_wrong(rows: list[dict], sensitive) -> str:
    """Wrong accepts named with their error, except on images held back for E22 (counted only)."""
    w = wrong(rows)
    shown = [f"{r['roi'] if r['set'] == 'main' else 'files ' + r['item'] + ', ' + r['sem'] + ', ' + r['roi']} "
             f"{r['signed_error_pp']:+.2f} points ({'fast scan' if r['stage'] == 1 else 'after the slow scan'})"
             for r in w if r["item"] not in sensitive]
    hidden = [r for r in w if r["item"] in sensitive]
    if hidden:
        shown.append(f"{len(hidden)} on images held back for E22 "
                     f"({sum(r['roi'] in SHELL_FIELDS for r in hidden)} of them on 9 h Overview images)")
    return "; ".join(shown) or "none"


SCORE_HEAD = ["| | Wrong accepts (more than 5 points off) | Answered | Mean error, answered (points) | "
              "Mean error, all (points) | Largest accepted error (points) | Beam (x fast scan) | Slow scans |",
              "|---|---|---|---|---|---|---|---|"]


def sweep_md(by_tau: dict) -> list[str]:
    md = ["| Limit (points) | Wrong accepts | Answered | Mean error, answered (points) | Mean error, all (points) | "
          "Beam (x fast scan) | Slow scans | Accepted fast / after slow / unanswered |",
          "|---|---|---|---|---|---|---|---|"]
    for tau, m in by_tau.items():
        t = f"**{tau:.1f}**" if tau == TAU else f"{tau:.1f}"
        md.append(f"| {t} | {m['wrong_accepts']} | {m['n_accepted']}/{m['n']} | {f2(m['mae_accepted_pp'])} | "
                  f"{f2(m['mae_all_pp'])} | {m['raw_beam']:.2f} | {m['slow_scans']} | "
                  f"{m['accepted_step1']} / {m['accepted_step2']} / {m['abstained']} |")
    return md


def write_summary(out: Path, res: dict, rehearsal: bool) -> None:
    sc, rows_by, table = res["scores"], res["rows_by"], res["trio_table"]
    v_label, v_text = res["verdict"]
    sensitive = res["sensitive_items"]
    md = ["# E23: the same rule and the same 2.5-point limit on freshly trained models", ""]
    if rehearsal:
        md += ["**REHEARSAL WITH FABRICATED SEEDS 3-5 (seeds 0-2 shifted by fixed made-up amounts). These are not "
               "results.**", ""]
    md += ["Design fixed before any new model was trained: `logs/e23_choices_before_run.md` (pushed in commit "
           "83a006a). Nine new outer models (seeds 3, 4, 5 of the three folds) were trained with the same command, "
           "code, settings and 48 starter images as seeds 0, 1, 2; final-step weights, nothing selected. The rule "
           "(`src/ours/agreement.py`) and its 2.5-point limit are unchanged. The fields, labels and limit are the "
           "old ones, so this tests the randomness of training, not new metal.", "",
           f"## Verdict (reading fixed before training): {v_label}", "",
           f"**{v_label}**: {v_text}", "",
           "The reading: \"holds up\" if the fresh trio makes no wrong accept on either set; \"holds up except where "
           "explained\" if its wrong accepts are only on images of the two 9 h Overviews; \"fails\" for any other "
           "wrong accept. A wrong accept is an answered reading more than 5 points off.", "",
           "In short (limit 2.5 points):", ""]
    for s, what in (("main", "of the 12 held-out fields"), ("other", "of the 35 fast images from other microscopes")):
        o, f = sc[(OLD, s)], sc[(FRESH, s)]
        md.append(f"- Fresh models answered {f['n_accepted']} {what} with {f['wrong_accepts']} wrong, mean error "
                  f"{f2(f['mae_accepted_pp'])} points, beam {f['raw_beam']:.2f}x the fast scan. Old models (E12): "
                  f"{o['n_accepted']} answered, {o['wrong_accepts']} wrong, {f2(o['mae_accepted_pp'])} points, "
                  f"{o['raw_beam']:.2f}x.")
    c = {s: trio_counts(table, s) for s in SETS}
    md += [f"- Over all 20 trios of the six models: {c['main']['0']} of 20 make no wrong accept on the 12 fields, "
           f"{c['other']['0']} of 20 none on the other microscopes.",
           f"- Wrong accepts of the fresh trio: 12 fields: {describe_wrong(rows_by[(FRESH, 'main')], sensitive)}. "
           f"Other microscopes: {describe_wrong(rows_by[(FRESH, 'other')], sensitive)}.", "",
           "## Checks before any number of the new models", "",
           *[f"- E12 reproduced with seeds 0-2 at 2.5 points, {x}." for x in res["guard"]],
           f"- {res['n_e12_rows']} decisions and final estimates of seeds 0-2 (both sets, every limit from 1 to 4) "
           "equal E12's stored rows exactly.",
           "- 12 fields: every per-seed fast fraction computed from the cached maps equals the cache's own record "
           "(all six seeds), and for seeds 0-2 the fast and fused fractions equal `results/e3/heldout.csv` exactly; "
           "every cache was written by the checkpoint now in `runs/`.",
           "- Other microscopes, seeds 3-5: same 35 pairs, reference fractions and scan costs as E12; every row was "
           "predicted with the checkpoint now in `runs/`.", "",
           "## Old trio against fresh trio, limit 2.5 points", "", *SCORE_HEAD,
           score_line("12 fields, old trio (0-1-2) = E12", sc[(OLD, "main")]),
           score_line("**12 fields, fresh trio (3-4-5)**", sc[(FRESH, "main")]),
           score_line("Other microscopes, old trio (0-1-2) = E12", sc[(OLD, "other")], sensitive),
           score_line("**Other microscopes, fresh trio (3-4-5)**", sc[(FRESH, "other")], sensitive), "",
           "Mean errors: on the 12 fields, fields within a specimen, then specimens (as E12); on the other "
           "microscopes a plain mean over images. Beam: dwell x pixels; a field that gets the slow scan pays fast + "
           "slow; total over the fast scans alone.", "",
           "Without the rule, same three-model mean, every field answered:", "", *SCORE_HEAD]
    for s in SETS:
        for trio in (OLD, FRESH):
            for slow in (False, True):
                md.append(score_line(f"{'12 fields' if s == 'main' else 'Other microscopes'}, "
                                     f"{'always slow (fused)' if slow else 'always fast'}, "
                                     f"{kind(trio)} trio ({label(trio)})", res["always"][(trio, s, slow)], sensitive))
    md += ["", "## Predictions written before training", "", "| | Prediction | Came true | What happened |",
           "|---|---|---|---|"]
    for p in res["predictions"]:
        md.append(f"| {p['id']} | {p['prediction']} | {'yes' if p['holds'] else 'no'} | {p['evidence']} |")
    md += ["", "Predictions 1 and 2 are counted over all 20 trios (the old trio is one of them); prediction 3 is about "
           "the fresh trio only.", "", "## 12 held-out fields, field by field, limit 2.5 points", "",
           "Spread = largest minus smallest of the three models' fractions on the fast scan. Errors are signed "
           "(reading minus label).", "",
           "| Field | Old: spread | Old: fast error | Old: decision | Old: final error | Fresh: spread | "
           "Fresh: fast error | Fresh: decision | Fresh: final error |", "|---|---|---|---|---|---|---|---|---|"]
    for o, f in zip(rows_by[(OLD, "main")], rows_by[(FRESH, "main")]):
        name = f"{o['roi']} (shell)" if o["shell_field"] else o["roi"]
        md.append(f"| {name} | {o['fast_range_pp']:.2f} | {o['fast_signed_error_pp']:+.2f} | {o['decision']} | "
                  f"{o['signed_error_pp']:+.2f} | {f['fast_range_pp']:.2f} | {f['fast_signed_error_pp']:+.2f} | "
                  f"{f['decision']} | {f['signed_error_pp']:+.2f} |")
    md += ["", f"![spread against error]({FIG_NAME})", "",
           f"`{FIG_NAME}`: each point is one field read by one trio. Left of the dashed line the three models agree "
           "within 2.5 points and the fast reading is accepted; a point in the grey box would be a wrong accept. "
           "Right of the line the rule takes the slow scan; the final errors after it are in the table above. Rings "
           "mark the two 9 h Overviews.", "",
           "## Fresh trio, limit from 1 to 4 points (for information; the limit stays 2.5)", "",
           "12 held-out fields:", "", *sweep_md(res["sweep"][(FRESH, "main")]), "",
           "Other microscopes:", "", *sweep_md(res["sweep"][(FRESH, "other")]), ""]
    # 20 trios
    md += ["## All 20 trios of seeds 0-5, limit 2.5 points", "",
           "1 old trio, 1 fully fresh, 18 mixed. The trios share models and fields, so this shows a spread, not 20 "
           "independent tests; no confidence interval is computed from it.", "",
           "| Set | Trios with 0 wrong accepts | 1 | 2 or more |", "|---|---|---|---|"]
    for s in SETS:
        c = trio_counts(table, s)
        md.append(f"| {SET_NAME[s]} | {c['0']} | {c['1']} | {c['2+']} |")
    md += ["", "Where the wrong accepts fall (number of trios):", ""]
    main_w = Counter(r["roi"] for (t, s), rs in rows_by.items() if s == "main" for r in wrong(rs))
    md.append("- 12 fields: " + ("; ".join(f"{k}{' (shell)' if k in SHELL_FIELDS else ''}: {v}"
                                          for k, v in sorted(main_w.items())) or "none"))
    other_w = [r for (t, s), rs in rows_by.items() if s == "other" for r in wrong(rs)]
    open_w = Counter(f"files {r['item']}, {r['sem']}, {r['roi']}" for r in other_w if r["item"] not in sensitive)
    hidden = [r for r in other_w if r["item"] in sensitive]
    md.append("- Other microscopes: " + ("; ".join(f"{k}: {v}" for k, v in sorted(open_w.items())) or "none")
              + (f". Plus {len(hidden)} wrong accept(s) on images that E12 or the fresh trio left unanswered "
                 f"(totals only, see the privacy note below; {sum(r['roi'] in SHELL_FIELDS for r in hidden)} of "
                 "them on 9 h Overview images)." if hidden else "."))
    sc_main = slow_counts(rows_by, "main")
    md += ["", "How often each held-out field is sent to the slow scan (number of trios out of 20; the three fields "
           "of prediction 2 in bold):", "", "| Field | Trios |", "|---|---|"]
    for f, n in sorted(sc_main.items(), key=lambda kv: (-kv[1], kv[0])):
        md.append(f"| {'**' + f + '**' if f in OLD_SLOW_FIELDS else f} | {n} |")
    md += ["", "Range over the 20 trios (smallest / median / largest):", "",
           "| Set | Answered | Mean error, answered (points) | Largest accepted error (points) | Beam (x fast scan) |",
           "|---|---|---|---|---|"]
    for s in SETS:
        t = [x for x in table if x["set"] == s]
        cells = []
        for key, fmt in (("n_accepted", "{:.0f}"), ("mae_accepted_pp", "{:.2f}"), ("largest_accepted_pp", "{:.2f}"),
                         ("raw_beam", "{:.2f}")):
            if key == "largest_accepted_pp" and s == "other":  # may be an image held back for E22
                cells.append("in `trios.csv`")
                continue
            lo, med, hi = spread(x[key] for x in t)
            cells.append(" / ".join(fmt.format(v) for v in (lo, med, hi)))
        md.append(f"| {SET_NAME[s]} | " + " | ".join(cells) + " |")
    # other microscopes, totals
    fo = rows_by[(FRESH, "other")]
    md += ["", "## Other microscopes, fresh trio, per instrument (limit 2.5 points)", "", *SCORE_HEAD]
    for sem in e12.SEM_ORDER:
        md.append(score_line(sem, score([r for r in fo if r["sem"] == sem], "other"), sensitive))
    unans = [r for r in fo if not r["accepted"]]
    fast_bad = [r for r in fo if abs(r["fast_signed_error_pp"]) > TOL]
    md += ["", f"Unanswered by the fresh trio: {len(unans)} of 35 images (E12: {len(res['e12_unanswered'])}), "
           f"{sum(r['item'] in res['e12_unanswered'] for r in unans)} of them also unanswered by E12. "
           f"Fast readings more than 5 points off: {len(fast_bad)} of 35; accepted from the fast scan: "
           f"{sum(r['accepted'] and r['stage'] == 1 for r in fast_bad)}, sent to the slow scan: "
           f"{sum(r['slow_scan'] for r in fast_bad)}.", "",
           "Privacy note: E22 asks a person to count carbide on the images E12 left unanswered, without seeing any "
           "model number or label. So this summary gives only totals for images that E12 or the fresh trio left "
           "unanswered; their per-image numbers are in the CSVs.", "",
           "## Limits", "",
           "- Same 12 fields from 3 specimens, same labels, same limit: their errors had been seen for seeds 0-2. "
           "Only the training randomness is new. New metal with new labels (E19) would be the stronger test; it was run on "
           "17 Dec on five labelled images with seeds 0-2.",
           "- One fresh trio decides the verdict. The 20 trios overlap and are not independent.",
           "- 12 fields is a small number: one field more or less outside 5 points changes the count.", "",
           "## Files", "",
           "- `fractions.csv`: per field / image, the fast and fused fraction of every seed 0-5, the label fraction "
           "and the scan costs (the input of everything below).",
           "- `old_fresh_rows.csv`: old and fresh trio, every limit 1 to 4, one row per field or image.",
           "- `all_trios_rows.csv`: the 20 trios at 2.5, one row per field or image.",
           "- `trios.csv`: one row per trio and set. `sweep.csv`: the sweep tables. `summary.json`: headline, "
           "predictions and verdict, read by `scripts/e23_verify.py`.",
           "- `other_sem_seeds345.csv`: the other-microscope fractions of seeds 3-5 "
           "(`scripts/e23_other_sem_predict.py`); `predict_check.md`: that script on an E12 model against E12.",
           "- `verify.md`: the independent recomputation (`scripts/e23_verify.py`).",
           "- The sha256 of all 18 checkpoints used (seeds 0-5, three folds) is in `summary.json`.", "", "---",
           f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by `scripts/e23_fresh_models.py`."]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main


def evaluate(main_items, other_items, out: Path, rehearsal: bool = False) -> dict:
    items_by_set = {"main": main_items, "other": other_items}
    table, rows_by = trio_table(items_by_set)
    scores = {(t, s): score(rows_by[(t, s)], s) for t in (OLD, FRESH) for s in SETS}
    guard = reproduction_guard({s: scores[(OLD, s)] for s in SETS})
    old_slow = {r["roi"] for r in rows_by[(OLD, "main")] if r["slow_scan"]}
    if old_slow != set(OLD_SLOW_FIELDS):
        raise ReproductionError(f"seeds 0-2 send {sorted(old_slow)} to the slow scan, not the three fields the "
                                "design names")
    sweep = {(t, s): {tau: score(apply_trio(items_by_set[s], t, tau), s) for tau in TAUS}
             for t in (OLD, FRESH) for s in SETS}
    res = {
        "scores": scores, "rows_by": rows_by, "trio_table": table, "guard": guard, "sweep": sweep,
        "always": {(t, s, slow): always(items_by_set[s], t, slow, s) for t in (OLD, FRESH) for s in SETS
                   for slow in (False, True)},
        "predictions": evaluate_predictions(rows_by),
        "verdict": verdict(rows_by[(FRESH, "main")], rows_by[(FRESH, "other")]),
        "e12_unanswered": {it["item"] for it in other_items if it.get("e12_decision") == "abstain"},
    }
    res["sensitive_items"] = res["e12_unanswered"] | {r["item"] for r in rows_by[(FRESH, "other")]
                                                       if not r["accepted"]}
    return res


def write_outputs(main_items, other_items, res: dict, out: Path, n_e12_rows: int, rehearsal: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    res["n_e12_rows"] = n_e12_rows
    frac_fields = ["set", "specimen", "fold", "roi", "item", "sem", "e12_decision", "reference_fraction",
                   "cost_fast", "cost_slow", *(f"fast_fraction_seed{s}" for s in ALL_SEEDS),
                   *(f"fused_fraction_seed{s}" for s in ALL_SEEDS), *(f"fused_mode_seed{s}" for s in ALL_SEEDS)]
    e12_main = {r["item"]: r["decision"] for r in e12.read_csv(E12_DIR / "main_fields_rows.csv")
                if float(r["tau_pp"]) == TAU}
    e12.write_csv(out / "fractions.csv", [
        {"set": it["set"], "specimen": it["specimen"], "fold": it["fold"], "roi": it["roi"], "item": it["item"],
         "sem": it["sem"], "e12_decision": it.get("e12_decision", e12_main.get(it["item"])),
         "reference_fraction": it["reference"], "cost_fast": it["cost_fast"], "cost_slow": it["cost_slow"],
         **{f"fast_fraction_seed{s}": it["fast"][s] for s in ALL_SEEDS},
         **{f"fused_fraction_seed{s}": it["fused"][s] for s in ALL_SEEDS},
         **{f"fused_mode_seed{s}": it["modes"][s] for s in ALL_SEEDS}} for it in main_items + other_items],
        frac_fields)
    items_by_set = {"main": main_items, "other": other_items}
    e12.write_csv(out / "old_fresh_rows.csv", [r for t in (OLD, FRESH) for s in SETS for tau in TAUS
                                               for r in apply_trio(items_by_set[s], t, tau)])
    e12.write_csv(out / "all_trios_rows.csv", [r for rs in res["rows_by"].values() for r in rs])
    e12.write_csv(out / "trios.csv", res["trio_table"])
    e12.write_csv(out / "sweep.csv", [
        {"trio": label(t), "trio_kind": kind(t), "set": s, "tau_pp": tau,
         **{k: v for k, v in m.items() if k not in ("wrong_items", "wrong_rois")}}
        for (t, s), by_tau in res["sweep"].items() for tau, m in by_tau.items()])
    summary = {
        "rehearsal_with_fabricated_seeds_3_5": rehearsal,
        "tau_pp": TAU, "tolerance_pp": TOL,
        "e12_reproduced": {s: list(headline(res["scores"][(OLD, s)])) for s in SETS},
        "fresh": {s: {"headline": list(headline(res["scores"][(FRESH, s)])),
                      "wrong_items": res["scores"][(FRESH, s)]["wrong_items"],
                      "largest_accepted_pp": res["scores"][(FRESH, s)]["largest_accepted_pp"]} for s in SETS},
        "trio_counts": {s: trio_counts(res["trio_table"], s) for s in SETS},
        "slow_scan_trios_per_field": dict(slow_counts(res["rows_by"], "main")),
        "predictions": [{k: p[k] for k in ("id", "holds", "evidence")} for p in res["predictions"]],
        "verdict": res["verdict"][0], "verdict_reason": res["verdict"][1],
        "checkpoint_sha256": {} if rehearsal else checkpoints(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    figure(res["rows_by"][(OLD, "main")], res["rows_by"][(FRESH, "main")], out / FIG_NAME)
    write_summary(out, res, rehearsal)


def missing_fresh_inputs(runs_root=RUNS, cache_root=CACHE, fresh_csv=FRESH_OTHER_CSV) -> list[str]:
    """What is not there yet among the nine fresh models' checkpoints, 12-field caches and the prediction CSV."""
    missing = []
    for specimen in SPECIMENS:
        for seed in FRESH:
            for p in (runs_root / f"outer_{specimen}" / f"seed{seed}" / "final.pt",
                      cache_root / f"outer_{specimen}" / f"seed{seed}" / "meta.json"):
                if not p.exists():
                    missing.append(str(p))
    if not Path(fresh_csv).exists():
        missing.append(f"{fresh_csv} (run scripts/e23_other_sem_predict.py first)")
    return missing


def checkpoints(cache_root=CACHE) -> dict:
    """fold/seed -> checkpoint sha256 as the 12-field caches record it (checked against runs/ on loading)."""
    return {f"outer_{sp}/seed{k}": json.loads((cache_root / f"outer_{sp}" / f"seed{k}" / "meta.json").read_text(
        encoding="utf-8"))["checkpoint_sha256"] for sp in SPECIMENS for k in ALL_SEEDS}


def fabricate_fresh(main_items, other_items) -> None:
    """Rehearsal only: seeds 3-5 = seeds 0-2 plus fixed made-up shifts (never real results)."""
    shifts = {3: 0.006, 4: -0.009, 5: 0.013}
    for it in main_items + other_items:
        for k, d in shifts.items():
            it["fast"][k] = min(1.0, max(0.0, it["fast"][k - 3] + d * (1 + sum(map(ord, it["item"])) % 3)))
            it["fused"][k] = min(1.0, max(0.0, it["fused"][k - 3] + d / 2))
            it["modes"][k] = it["modes"][k - 3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old-only", action="store_true", help="reproduce E12 with seeds 0-2 and stop")
    ap.add_argument("--rehearse", metavar="DIR", help="whole pipeline with fabricated seeds 3-5, written to DIR")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")
    # first, with seeds 0-2 only: E12's headline and stored decisions, or stop
    main_items = load_main_items(OLD)
    other_items = load_other_items(None)
    n_rows = check_against_e12_rows(main_items, other_items)
    old = {s: score(apply_trio(it, OLD, TAU), s) for s, it in (("main", main_items), ("other", other_items))}
    for line in reproduction_guard(old):
        print(f"E12 reproduced: {line}")
    print(f"{n_rows} decisions of seeds 0-2 equal E12's stored rows", flush=True)
    if a.old_only:
        return 0
    out = Path(a.rehearse) if a.rehearse else Path(a.out)
    if a.rehearse:
        fabricate_fresh(main_items, other_items)
    else:  # only now the new models' fractions are read
        missing = missing_fresh_inputs()
        if missing:
            raise SystemExit("not all nine fresh models are ready; missing: " + ", ".join(missing))
        main_items = load_main_items(ALL_SEEDS)
        other_items = load_other_items(FRESH_OTHER_CSV)
    res = evaluate(main_items, other_items, out, rehearsal=bool(a.rehearse))
    write_outputs(main_items, other_items, res, out, n_rows, rehearsal=bool(a.rehearse))
    print(f"verdict: {res['verdict'][0]} - {res['verdict'][1]}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
