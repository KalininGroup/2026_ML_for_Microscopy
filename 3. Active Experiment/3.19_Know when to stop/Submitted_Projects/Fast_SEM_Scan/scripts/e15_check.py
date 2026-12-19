"""E15: recompute the E12 headline at τ = 2.5 pp from the saved fractions with plain pandas, and compare.

    .venv/Scripts/python.exe -I scripts/e15_check.py      # writes results/e15_e12/check.md

Imports nothing from src/ours or the E12/E15 scripts. Reads results/e15_e12/heldout.csv,
results/e15_other_sem/{roi_results.csv, fused_pairs.csv}, data/processed/index.json (dwell, crop) and the
numbers to check in results/e15_e12/sweep.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TAU, TOL = 2.5, 5.0


def rule(fast: pd.DataFrame, fused: pd.DataFrame) -> pd.DataFrame:
    """fast, fused: one row per item, columns seed0..2 (fractions). Two-step seed-agreement rule."""
    d = pd.DataFrame({"fast_est": fast.mean(axis=1), "fast_rng": (fast.max(axis=1) - fast.min(axis=1)) * 100,
                      "fused_est": fused.mean(axis=1), "fused_rng": (fused.max(axis=1) - fused.min(axis=1)) * 100})
    d["slow"] = d.fast_rng > TAU
    d["accepted"] = ~d.slow | (d.fused_rng <= TAU)
    d["est"] = d.fast_est.where(~d.slow, d.fused_est)
    return d


def wide(df, key, value):
    return df.pivot(index=key, columns="seed", values=value)


regions = {r["roi"]: r for r in json.loads((ROOT / "data/processed/index.json").read_text())["regions"]}
h = pd.read_csv(R / "e15_e12/heldout.csv")
m = rule(wide(h[h.state == "bse_low"], "roi", "estimate"), wide(h[h.state == "bse_low+bse_high"], "roi", "estimate"))
m["ref"] = h.groupby("roi").reference_fraction.first()
m["specimen"] = h.groupby("roi").held_out_specimen.first()
m["err"] = (m.est - m.ref).abs() * 100
px = {roi: r["crop_yxhw"][2] * r["crop_yxhw"][3] for roi, r in regions.items()}
m["c_fast"] = [regions[r]["views"]["bse_low"]["dwell_s"] * 1e6 * px[r] for r in m.index]
m["c_slow"] = [regions[r]["views"]["bse_high"]["dwell_s"] * 1e6 * px[r] for r in m.index]
main = {"wrong_accepts": int((m.accepted & (m.err > TOL)).sum()),
        "coverage": m.groupby("specimen").accepted.mean().mean(),
        "mae_all_pp": m.groupby("specimen").err.mean().mean(),
        "raw_beam": (m.c_fast + m.c_slow * m.slow).sum() / m.c_fast.sum(),
        "slow_scans": int(m.slow.sum()),
        "near_misses": int((m.accepted & (m.err > 3) & (m.err <= TOL)).sum())}

o = pd.read_csv(R / "e15_other_sem/roi_results.csv")
p = pd.read_csv(R / "e15_other_sem/fused_pairs.csv")
fast_ids = sorted(p.fast_file_id.unique())
ob = rule(wide(o[o.file_id.isin(fast_ids)], "file_id", "predicted_fraction"), wide(p, "fast_file_id", "fused_fraction"))
first = o[o.seed == 0].set_index("file_id")
ob["ref"] = first.loc[ob.index, "reference_fraction"]
ob["sem"] = first.loc[ob.index, "sem"]
ob["err"] = (ob.est - ob.ref).abs() * 100
ob["wrong"] = ob.accepted & (ob.err > TOL)
groups = {"all": ob, "unseen (VEGA3)": ob[ob["sem"] == "VEGA3 XMH"],
          "seen (PFIB + Zeiss)": ob[ob["sem"] != "VEGA3 XMH"]}
other = {g: {"wrong_accepts": int(d.wrong.sum()), "coverage": d.accepted.mean(), "mae_all_pp": d.err.mean(),
             "n": len(d)} for g, d in groups.items()}

s = pd.read_csv(R / "e15_e12/sweep.csv")
lines = ["# E15: independent recomputation of the E12 headline (τ = 2.5 pp)", "",
         "`scripts/e15_check.py`: plain pandas from the saved fractions; imports nothing from `src/ours` or the "
         "E12/E15 scripts. Compared with `results/e15_e12/sweep.csv` (written by `scripts/e15_summary.py`).", "",
         "| Set | Quantity | Recomputed | sweep.csv | Match |", "|---|---|---|---|---|"]
ok = True
for set_name, group, vals in [("main", "all", main)] + [("other_fast_bse", g, v) for g, v in other.items()]:
    row = s[(s.set == set_name) & (s.group == group) & (s.tau_pp == TAU)].iloc[0]
    for k, v in vals.items():
        same = abs(float(v) - float(row[k])) < 1e-9
        ok &= same
        lines.append(f"| {set_name} {group} | {k} | {v:.4f} | {float(row[k]):.4f} | {'yes' if same else 'NO'} |")
lines += ["", f"All match: {'yes' if ok else 'NO'}."]
(R / "e15_e12/check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
sys.stdout.reconfigure(errors="replace")
print("\n".join(lines))
raise SystemExit(0 if ok else 1)
