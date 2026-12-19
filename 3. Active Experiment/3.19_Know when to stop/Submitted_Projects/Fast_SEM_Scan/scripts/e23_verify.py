"""Independent check of E23 (plain pandas; imports nothing from src/ or from the E12/E23 scripts).

    .venv/Scripts/python.exe -I scripts/e23_verify.py          # checks results/e23_fresh_models/, writes verify.md

1. Inputs traced to their sources: every per-seed fraction in fractions.csv against the file it came from (the
   12 fields: the caches' meta.json for all six seeds and results/e3/heldout.csv for seeds 0-2; the other
   microscopes: E12's stored rows for seeds 0-2 and other_sem_seeds345.csv for seeds 3-5).
2. From fractions.csv alone, the E12 rule is recomputed for all 20 trios at 2.5 points and for the old and fresh
   trios at every limit of the sweep (range of the three fractions <= limit: accept the fast mean; otherwise the
   slow scan, accept the fused mean if its range <= limit, otherwise no answer); then wrong accepts (more than
   5 points off), answered, mean errors (12 fields: fields within a specimen, then specimens; other microscopes:
   plain mean), beam, slow scans, largest accepted error.
3. Compared with trios.csv, sweep.csv and summary.json (E12 headline, trio counts, slow-scan counts, the three
   predictions, the verdict). Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAU, TOL = 2.5, 5.0
SEEDS = range(6)
OLD, FRESH = (0, 1, 2), (3, 4, 5)
SHELL = {"Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella"}
OLD_SLOW = {"AsCast_Detail_Nital", "AsCast_Overview_Nital", "Q980_9h_AC_Detail_Nital"}
E12_HEADLINE = {"main": (0, 12, 12, 1.97, 7.25), "other": (0, 27, 35, 2.03, 7.21)}
INTS = ["n_accepted", "wrong_accepts", "slow_scans", "accepted_step1", "accepted_step2", "abstained"]
FLOATS = ["coverage", "mae_accepted_pp", "mae_all_pp", "raw_beam"]


def read(path) -> pd.DataFrame:
    return pd.read_csv(path)


def name(trio) -> str:
    return "-".join(map(str, trio))


def decide(f: pd.DataFrame, trio, tau: float) -> pd.DataFrame:
    fast = f[[f"fast_fraction_seed{s}" for s in trio]]
    fused = f[[f"fused_fraction_seed{s}" for s in trio]]
    d = pd.DataFrame({"set": f["set"], "specimen": f["specimen"], "roi": f["roi"], "item": f["item"],
                      "ref": f["reference_fraction"], "cost_fast": f["cost_fast"], "cost_slow": f["cost_slow"]})
    d["fast_rng"] = (fast.max(axis=1) - fast.min(axis=1)) * 100
    d["fused_rng"] = (fused.max(axis=1) - fused.min(axis=1)) * 100
    d["slow"] = d["fast_rng"] > tau
    d["acc"] = ~d["slow"] | (d["fused_rng"] <= tau)
    d["est"] = fast.mean(axis=1).where(~d["slow"], fused.mean(axis=1))
    d["err"] = (d["est"] - d["ref"]).abs() * 100
    d["fast_err"] = (fast.mean(axis=1) - d["ref"]).abs() * 100
    d["cost"] = d["cost_fast"] + d["cost_slow"].where(d["slow"], 0.0)
    d["wrong"] = d["acc"] & (d["err"] > TOL)
    return d


def measures(d: pd.DataFrame, set_name: str) -> dict:
    acc = d[d["acc"]]
    if set_name == "main":
        coverage = d.groupby("specimen")["acc"].mean().mean()
        mae_acc = acc.groupby("specimen")["err"].mean().mean() if len(acc) else np.nan
        mae_all = d.groupby("specimen")["err"].mean().mean()
    else:
        coverage = d["acc"].mean()
        mae_acc = acc["err"].mean() if len(acc) else np.nan
        mae_all = d["err"].mean()
    return {"n": len(d), "n_accepted": int(d["acc"].sum()), "wrong_accepts": int(d["wrong"].sum()),
            "coverage": coverage, "mae_accepted_pp": mae_acc, "mae_all_pp": mae_all,
            "raw_beam": d["cost"].sum() / d["cost_fast"].sum(), "slow_scans": int(d["slow"].sum()),
            "accepted_step1": int((d["acc"] & ~d["slow"]).sum()), "accepted_step2": int((d["acc"] & d["slow"]).sum()),
            "abstained": int((~d["acc"]).sum()), "largest_accepted_pp": acc["err"].max() if len(acc) else np.nan}


def close(a, b, tol=1e-9) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    return abs(float(a) - float(b)) <= tol


def source_checks(f: pd.DataFrame, folder: Path) -> tuple[list[str], list[str]]:
    lines, problems = [], []
    main = f[f["set"] == "main"].set_index("roi")
    n = 0
    for roi, r in main.iterrows():
        for s in SEEDS:
            meta = json.loads((ROOT / "cache/probs" / r["fold"] / f"seed{s}" / "meta.json").read_text(encoding="utf-8"))
            if meta["entries"][f"{roi}__bse_low"]["fraction_p50"] != r[f"fast_fraction_seed{s}"]:
                problems.append(f"{roi} seed {s}: fast fraction differs from meta.json")
            n += 1
    lines.append(f"- 12 fields, all six seeds: {n} fast fractions equal the caches' meta.json.")
    e3 = read(ROOT / "results/e3/heldout.csv")
    n = 0
    for state, col in (("bse_low", "fast"), ("bse_low+bse_high", "fused")):
        for _, r in e3[e3["state"] == state].iterrows():
            if main.loc[r["roi"], f"{col}_fraction_seed{int(r['seed'])}"] != r["estimate"]:
                problems.append(f"{r['roi']} seed {r['seed']} {state}: differs from results/e3/heldout.csv")
            n += 1
    lines.append(f"- 12 fields, seeds 0-2: {n} fast and fused fractions equal results/e3/heldout.csv.")
    other = f[f["set"] == "other"].set_index("item")
    e12 = read(ROOT / "results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv")
    e12 = e12[e12["tau_pp"] == TAU].set_index("item")
    cols = [f"{k}_fraction_seed{s}" for k in ("fast", "fused") for s in OLD] + [
        "reference_fraction", "cost_fast", "cost_slow"]
    diff = (other[cols] - e12.loc[other.index, cols]).abs().to_numpy().max()
    if diff != 0 or len(other) != 35:
        problems.append(f"other microscopes seeds 0-2: largest difference from E12's rows {diff}")
    lines.append(f"- Other microscopes, seeds 0-2: {len(other)} images x {len(cols)} values equal E12's stored rows.")
    p = folder / "other_sem_seeds345.csv"
    pr = read(p)
    n = 0
    for _, r in pr.iterrows():
        o = other.loc[r["item"]]
        s = int(r["seed"])
        if (o[f"fast_fraction_seed{s}"], o[f"fused_fraction_seed{s}"]) != (r["fast_fraction"], r["fused_fraction"]):
            problems.append(f"{r['item']} seed {s}: differs from {p.name}")
        n += 1
    if n != 35 * 3:
        problems.append(f"{p.name}: {n} rows, expected 105")
    lines.append(f"- Other microscopes, seeds 3-5: {n} fast and fused fractions equal {p.name}.")
    return lines, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(ROOT / "results/e23_fresh_models"))
    ap.add_argument("--no-source", action="store_true", help="skip step 1 (rehearsal and tests only)")
    a = ap.parse_args(argv)
    folder = Path(a.dir)
    f = read(folder / "fractions.csv")
    trios_csv = read(folder / "trios.csv")
    sweep_csv = read(folder / "sweep.csv")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    problems = []
    md = ["# E23 check: recomputed with plain pandas", "",
          "`scripts/e23_verify.py` imports nothing from `src/` or the E12/E23 scripts. It traces every input "
          "fraction to its source, recomputes the rule from `fractions.csv` alone and compares every count with "
          "`trios.csv`, `sweep.csv` and `summary.json`.", ""]
    if a.no_source:
        md += ["Step 1 (sources) skipped (--no-source).", ""]
    else:
        lines, p = source_checks(f, folder)
        md += ["## 1. Inputs against their sources", "", *lines, ""]
        problems += p
    if (f["set"] == "main").sum() != 12 or (f["set"] == "other").sum() != 35:
        problems.append("fractions.csv does not hold 12 fields and 35 images")

    # 2-3. every trio at 2.5
    rows, counts = {}, {"main": {"0": 0, "1": 0, "2+": 0}, "other": {"0": 0, "1": 0, "2+": 0}}
    worst = 0.0
    tri = trios_csv.set_index(["trio", "set"])
    for trio in combinations(SEEDS, 3):
        for s in ("main", "other"):
            d = decide(f[f["set"] == s], trio, TAU)
            rows[(trio, s)] = d
            m = measures(d, s)
            w = m["wrong_accepts"]
            counts[s]["0" if w == 0 else "1" if w == 1 else "2+"] += 1
            t = tri.loc[(name(trio), s)]
            for k in INTS:
                if int(t[k]) != m[k]:
                    problems.append(f"trio {name(trio)} {s} {k}: {m[k]} != trios.csv {t[k]}")
            for k in FLOATS + ["largest_accepted_pp"]:
                if not close(m[k], t[k]):
                    problems.append(f"trio {name(trio)} {s} {k}: {m[k]} != trios.csv {t[k]}")
                elif not (pd.isna(m[k]) and pd.isna(t[k])):
                    worst = max(worst, abs(float(m[k]) - float(t[k])))
    md += ["## 2. All 20 trios at 2.5 points", "", "| Set | Trios with 0 wrong accepts | 1 | 2 or more |",
           "|---|---|---|---|"]
    for s in ("main", "other"):
        md.append(f"| {s} | {counts[s]['0']} | {counts[s]['1']} | {counts[s]['2+']} |")
        if counts[s] != summary["trio_counts"][s]:
            problems.append(f"trio counts {s}: {counts[s]} != summary.json {summary['trio_counts'][s]}")
    # headlines
    md += ["", "| Trio | Set | Wrong accepts | Answered | Mean error, answered (points) | Beam (x fast scan) |",
           "|---|---|---|---|---|---|"]
    for trio in (OLD, FRESH):
        for s in ("main", "other"):
            m = measures(rows[(trio, s)], s)
            h = (m["wrong_accepts"], m["n_accepted"], m["n"], round(m["mae_accepted_pp"], 2), round(m["raw_beam"], 2))
            md.append(f"| {name(trio)} | {s} | {h[0]} | {h[1]}/{h[2]} | {h[3]:.2f} | {h[4]:.2f} |")
            if trio == OLD and h != E12_HEADLINE[s]:
                problems.append(f"E12 headline {s}: {h} != {E12_HEADLINE[s]}")
            if trio == FRESH and list(h) != summary["fresh"][s]["headline"]:
                problems.append(f"fresh headline {s}: {h} != summary.json {summary['fresh'][s]['headline']}")
    # sweep
    n_sweep = 0
    for _, r in sweep_csv.iterrows():
        trio = tuple(int(x) for x in str(r["trio"]).split("-"))
        m = measures(decide(f[f["set"] == r["set"]], trio, float(r["tau_pp"])), r["set"])
        for k in INTS:
            if int(r[k]) != m[k]:
                problems.append(f"sweep {r['trio']} {r['set']} {r['tau_pp']} {k}: {m[k]} != {r[k]}")
        for k in FLOATS:
            if not close(m[k], r[k]):
                problems.append(f"sweep {r['trio']} {r['set']} {r['tau_pp']} {k}: {m[k]} != {r[k]}")
        n_sweep += 1
    # slow-scan counts, predictions, verdict
    slow = {}
    for (trio, s), d in rows.items():
        if s == "main":
            for roi, v in zip(d["roi"], d["slow"]):
                slow[roi] = slow.get(roi, 0) + int(v)
    if slow != summary["slow_scan_trios_per_field"]:
        problems.append("slow-scan counts per field differ from summary.json")
    main_wrong = pd.concat([d[d["wrong"]] for (t, s), d in rows.items() if s == "main"])
    others = [v for k, v in slow.items() if k not in OLD_SLOW]
    fo = rows[(FRESH, "other")]
    holds = {"1a": bool(main_wrong["roi"].isin(SHELL).all()),
             "1b": bool(main_wrong["roi"].isin(SHELL).any()),
             "2": min(slow[k] for k in OLD_SLOW) > max(others),
             "3": not bool((fo["acc"] & ~fo["slow"] & (fo["err"] > TOL)).any())}
    for p in summary["predictions"]:
        if holds[p["id"]] != p["holds"]:
            problems.append(f"prediction {p['id']}: {holds[p['id']]} != summary.json {p['holds']}")
    fw = pd.concat([rows[(FRESH, "main")], rows[(FRESH, "other")]])
    fw = fw[fw["wrong"]]
    v = "Holds up" if fw.empty else "Holds up except where explained" if fw["roi"].isin(SHELL).all() else "Fails"
    if v != summary["verdict"]:
        problems.append(f"verdict: {v} != summary.json {summary['verdict']}")
    md += ["", f"Sweep rows recomputed: {n_sweep}. Predictions: " + ", ".join(
        f"{k} {'true' if x else 'false'}" for k, x in holds.items()) + f". Verdict: {v}.", "",
        f"Result: {'MATCH' if not problems else 'MISMATCH'}. Largest float difference against trios.csv "
        f"{worst:.3g} (order 1e-16 can only come from the order of summation).", *[f"- {p}" for p in problems], "",
        f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')}."]
    if summary.get("rehearsal_with_fabricated_seeds_3_5"):
        md.insert(2, "**REHEARSAL WITH FABRICATED SEEDS 3-5: checks the code only.**\n")
    (folder / "verify.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
