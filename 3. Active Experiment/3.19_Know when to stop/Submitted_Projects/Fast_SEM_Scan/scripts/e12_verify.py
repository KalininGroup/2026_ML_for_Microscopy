"""Independent check of E12 on the 12 held-out fields (plain pandas; imports nothing from the E12
script or from src/).

Reads only results/e12_seed_agreement_rule/main_fields_rows.csv (one row per field and tau) and,
for the comparison, the main-set rows of sweep.csv. From the per-seed fractions, the reference
fraction and the two view costs it recomputes the ranges, decisions, final estimates, errors and
beam, then every sweep number: wrong accepts, coverage, error over all fields (forced answer) and
over accepted fields (fields within a specimen, then specimens), raw beam, slow scans, accepted at
each step, abstained, near misses. Writes verify.md; exit code 1 on any mismatch.

    .venv/Scripts/python.exe scripts/e12_verify.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

TOL = 5.0
NEAR = 3.0
FAST = [f"fast_fraction_seed{s}" for s in (0, 1, 2)]
FUSED = [f"fused_fraction_seed{s}" for s in (0, 1, 2)]
INTS = ["wrong_accepts", "slow_scans", "accepted_step1", "accepted_step2", "abstained", "near_misses", "n_accepted"]
FLOATS = ["coverage", "mae_all_pp", "mae_accepted_pp", "raw_beam"]


def recompute_fields(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["v_fast_est"] = d[FAST].mean(axis=1)
    d["v_fast_rng"] = (d[FAST].max(axis=1) - d[FAST].min(axis=1)) * 100
    d["v_fused_est"] = d[FUSED].mean(axis=1)
    d["v_fused_rng"] = (d[FUSED].max(axis=1) - d[FUSED].min(axis=1)) * 100
    d["v_slow"] = d["v_fast_rng"] > d["tau_pp"]
    d["v_acc"] = ~d["v_slow"] | (d["v_fused_rng"] <= d["tau_pp"])
    d["v_est"] = d["v_fast_est"].where(~d["v_slow"], d["v_fused_est"])
    d["v_err"] = (d["v_est"] - d["reference_fraction"]).abs() * 100
    d["v_cost"] = d["cost_fast"] + d["cost_slow"].where(d["v_slow"], 0.0)
    return d


def recompute_sweep(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for tau, g in d.groupby("tau_pp"):
        acc = g[g["v_acc"]]
        per_spec = g.groupby("specimen")
        acc_spec = acc.groupby("specimen")["v_err"].mean()
        out.append({
            "tau_pp": tau,
            "n_accepted": int(g["v_acc"].sum()),
            "wrong_accepts": int((acc["v_err"] > TOL).sum()),
            "coverage": per_spec["v_acc"].mean().mean(),
            "mae_all_pp": per_spec["v_err"].mean().mean(),
            "mae_accepted_pp": acc_spec.mean() if len(acc_spec) else float("nan"),
            "raw_beam": g["v_cost"].sum() / g["cost_fast"].sum(),
            "slow_scans": int(g["v_slow"].sum()),
            "accepted_step1": int((g["v_acc"] & ~g["v_slow"]).sum()),
            "accepted_step2": int((g["v_acc"] & g["v_slow"]).sum()),
            "abstained": int((~g["v_acc"]).sum()),
            "near_misses": int(((acc["v_err"] > NEAR) & (acc["v_err"] <= TOL)).sum()),
        })
    return pd.DataFrame(out)


def compare(d: pd.DataFrame, ours: pd.DataFrame, theirs: pd.DataFrame) -> tuple[list[str], list[str], float]:
    """(integer and per-field problems, float problems, largest absolute float difference)."""
    problems, fproblems, worst = [], [], 0.0
    # per field: decision, final estimate and error as saved by the E12 script
    for col, vcol in (("accepted", "v_acc"), ("slow_scan", "v_slow")):
        bad = d[d[col].astype(str) != d[vcol].astype(str)]
        problems += [f"{r.roi} tau {r.tau_pp}: {col} {r[col]} != {r[vcol]}" for _, r in bad.iterrows()]
    for col, vcol in (("final_estimate", "v_est"), ("error_pp", "v_err"), ("fast_range_pp", "v_fast_rng"),
                      ("cost_charged", "v_cost")):
        diff = (d[col] - d[vcol]).abs().max()
        worst = max(worst, float(diff))
        if diff > 1e-12:
            fproblems.append(f"{col}: largest difference {diff}")
    m = ours.merge(theirs, on="tau_pp", suffixes=("_v", "_e12"))
    if len(m) != len(ours):
        problems.append("tau values differ between the rows and sweep.csv")
    for _, r in m.iterrows():
        for k in INTS:
            if int(r[f"{k}_v"]) != int(r[f"{k}_e12"]):
                problems.append(f"tau {r.tau_pp} {k}: {r[f'{k}_v']} != {r[f'{k}_e12']}")
        for k in FLOATS:
            a, b = r[f"{k}_v"], r[f"{k}_e12"]
            if pd.isna(a) and pd.isna(b):
                continue
            worst = max(worst, abs(a - b))
            if abs(a - b) > 1e-12 or f"{a:.2f}" != f"{b:.2f}":
                fproblems.append(f"tau {r.tau_pp} {k}: {a!r} != {b!r}")
    return problems, fproblems, worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="results/e12_seed_agreement_rule")
    a = ap.parse_args(argv)
    folder = Path(a.dir)
    rows = pd.read_csv(folder / "main_fields_rows.csv")
    if len(rows) != 12 * rows["tau_pp"].nunique():
        raise SystemExit(f"expected 12 fields per tau, got {len(rows)} rows")
    d = recompute_fields(rows)
    ours = recompute_sweep(d)
    sweep = pd.read_csv(folder / "sweep.csv")
    theirs = sweep[sweep["set"] == "main"][["tau_pp", *INTS, *FLOATS]]
    problems, fproblems, worst = compare(d, ours, theirs)
    md = ["# E12 check: 12 held-out fields recomputed with plain pandas", "",
          "`scripts/e12_verify.py` reads only `main_fields_rows.csv` (per-seed fractions, reference fraction, view "
          "costs) and recomputes ranges, decisions, estimates, errors, beam and every sweep number; it compares them "
          "with the E12 script's per-field columns and `sweep.csv`.", "",
          "| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam | Slow scans |",
          "|---|---|---|---|---|---|---|"]
    for _, r in ours.iterrows():
        md.append(f"| {r.tau_pp:.1f} | {int(r.wrong_accepts)} | {r.coverage:.2f} | {r.mae_all_pp:.2f} | "
                  f"{r.mae_accepted_pp:.2f} | {r.raw_beam:.2f} | {int(r.slow_scans)} |")
    ok = not problems and not fproblems
    md += ["", f"Result: {'MATCH' if ok else 'MISMATCH'}. Decisions and integers identical: "
           f"{'yes' if not problems else 'no'}; largest absolute difference of any float {worst:.3g}; "
           f"every float within 1e-12 and identical at 2 decimals: {'yes' if not fproblems else 'no'}. "
           "(A difference of order 1e-16 can only come from the order of summation.)"]
    md += [f"- {p}" for p in problems + fproblems]
    md += ["", f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')}."]
    (folder / "verify.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
