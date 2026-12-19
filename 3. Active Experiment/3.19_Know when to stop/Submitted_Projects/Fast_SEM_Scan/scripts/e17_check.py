"""E17: recompute the verdict and the E12 headline from the saved fractions with plain pandas, and compare.

    .venv/Scripts/python.exe -I scripts/e17_check.py      # writes results/e17_combined/check.md

Imports nothing from src/ours or the E12/E15/E16/E17 pipeline. The two-step rule and the table helper are the
pure functions rule() and wide() of scripts/e16_check.py, taken from its source with ast (that script runs at
import and writes E16's check.md, so it is not imported as a module). Recomputes (1) the numbers of the fixed
reading in logs/e17_choices_before_run.md from results/e17_combined/{e1_roi_results.csv, heldout.csv,
other_roi_results.csv, fused_pairs.csv}, compared with results/e17_combined/numbers.json; (2) the E12 headline at
τ = 2.5 pp (12 fields and the 35 fast BSE images, all and per instrument), compared with
results/e17_combined/sweep.csv; (3) file 190 at τ = 2.5 pp, compared with e12_other_sem_fast_bse_rows.csv.
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e17_combined"
FAST_PP, SLOW_PP, VEGA3, FILE_190 = 2.13, 1.41, "VEGA3 XMH", 190


def load_pure(path: Path, names=("rule", "wide"), consts=("TAU", "TOL")) -> dict:
    """The named top-level functions and constants of a script, without running anything else in it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names) or
            (isinstance(n, ast.Assign) and {t.id for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
             & set(consts))]
    ns = {"pd": pd}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    missing = [x for x in (*names, *consts) if x not in ns]
    if missing:
        raise SystemExit(f"{path.name}: {missing} not found")
    return ns


c16 = load_pure(ROOT / "scripts/e16_check.py")
rule, wide, TAU, TOL = c16["rule"], c16["wide"], c16["TAU"], c16["TOL"]

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(OUT))
D = Path(ap.parse_args().dir)
if D.resolve() != OUT.resolve():
    raise SystemExit(f"refusing {D}: E17 writes only to {OUT}")

lines = ["# E17: independent recomputation of the verdict and the headline", "",
         "`scripts/e17_check.py`: plain pandas from the saved fractions; imports nothing from `src/ours` or the "
         "E12/E15/E16/E17 pipeline (the rule is `rule()` of `scripts/e16_check.py`, read from its source).", "",
         "| Quantity | Recomputed | Saved | Match |", "|---|---|---|---|"]
ok = True


def compare(name, v, saved):
    global ok
    if isinstance(v, (str, bool)):
        same = v == saved
        lines.append(f"| {name} | {v} | {saved} | {'yes' if same else 'NO'} |")
    else:
        same = abs(float(v) - float(saved)) < 1e-9
        lines.append(f"| {name} | {float(v):.4f} | {float(saved):.4f} | {'yes' if same else 'NO'} |")
    ok &= same


# E12 at τ = 2.5 pp on the 12 fields
regions = {r["roi"]: r for r in json.loads((ROOT / "data/processed/index.json").read_text())["regions"]}
h = pd.read_csv(D / "heldout.csv")
m = rule(wide(h[h.state == "bse_low"], "roi", "estimate"), wide(h[h.state == "bse_low+bse_high"], "roi", "estimate"))
m["ref"] = h.groupby("roi").reference_fraction.first()
m["specimen"] = h.groupby("roi").held_out_specimen.first()
m["err"] = (m.est - m.ref).abs() * 100
px = {roi: r["crop_yxhw"][2] * r["crop_yxhw"][3] for roi, r in regions.items()}
m["c_fast"] = [regions[r]["views"]["bse_low"]["dwell_s"] * 1e6 * px[r] for r in m.index]
m["c_slow"] = [regions[r]["views"]["bse_high"]["dwell_s"] * 1e6 * px[r] for r in m.index]
main = {"wrong_accepts": int((m.accepted & (m.err > TOL)).sum()), "coverage": m.groupby("specimen").accepted.mean().mean(),
        "mae_all_pp": m.groupby("specimen").err.mean().mean(), "raw_beam": (m.c_fast + m.c_slow * m.slow).sum() / m.c_fast.sum(),
        "slow_scans": int(m.slow.sum()), "near_misses": int((m.accepted & (m.err > 3) & (m.err <= TOL)).sum())}

# E12 at τ = 2.5 pp on the 35 fast BSE images of the other microscopes
o = pd.read_csv(D / "other_roi_results.csv")
p = pd.read_csv(D / "fused_pairs.csv")
fast_ids = sorted(p.fast_file_id.unique())
ob = rule(wide(o[o.file_id.isin(fast_ids)], "file_id", "predicted_fraction"), wide(p, "fast_file_id", "fused_fraction"))
first = o[o.seed == 0].set_index("file_id")
ob["ref"] = first.loc[ob.index, "reference_fraction"]
ob["sem"] = first.loc[ob.index, "sem"]
ob["err"] = (ob.est - ob.ref).abs() * 100
ob["wrong"] = ob.accepted & (ob.err > TOL)
groups = {"all": ob, **{sem: ob[ob["sem"] == sem] for sem in sorted(ob["sem"].unique())}}
other = {g: {"wrong_accepts": int(d.wrong.sum()), "coverage": d.accepted.mean(), "mae_all_pp": d.err.mean(), "n": len(d)}
         for g, d in groups.items()}

# 1. the fixed reading
e = pd.read_csv(D / "e1_roi_results.csv")
fast, slow = e[e.view == "bse_low"].error_pp.mean(), e[e.view == "bse_high"].error_pp.mean()
better = fast < FAST_PP and slow < SLOW_PP and main["wrong_accepts"] == 0
safe = better and other[VEGA3]["wrong_accepts"] == 0 and other[VEGA3]["n"] == 11
word = "safe to recommend" if safe else ("better than both, not safe to recommend" if better else "not better than both")
n = json.loads((D / "numbers.json").read_text(encoding="utf-8"))["verdict"]
compare("rows: fast BSE, slow BSE (36 each)", f"{(e.view == 'bse_low').sum()}, {(e.view == 'bse_high').sum()}", "36, 36")
compare("mean fast BSE error, 36 rows (pp)", fast, n["mean_fast_bse_pp"])
compare("mean slow BSE error, 36 rows (pp)", slow, n["mean_slow_bse_pp"])
compare("wrong accepts, 12 fields, τ 2.5", main["wrong_accepts"], n["wrong_accepts_12"])
compare("wrong accepts, VEGA3 fast BSE, τ 2.5", other[VEGA3]["wrong_accepts"], n["wrong_accepts_vega3"])
compare("verdict", word, n["verdict"])

# 2. E12 headline against sweep.csv
sw = pd.read_csv(D / "sweep.csv")
for set_name, group, vals in [("main", "all", main)] + [("other_fast_bse", g, v) for g, v in other.items()]:
    row = sw[(sw.set == set_name) & (sw.group == group) & (sw.tau_pp == TAU)].iloc[0]
    for k, v in vals.items():
        compare(f"E12 τ 2.5, {set_name} {group}: {k}", v, row[k])

# 3. file 190
rows = pd.read_csv(D / "e12_other_sem_fast_bse_rows.csv")
r190 = rows[(rows["item"].astype(str).str.split("+").str[0] == str(FILE_190)) & (rows.tau_pp == TAU)].iloc[0]
compare("file 190, τ 2.5: accepted", bool(ob.loc[FILE_190, "accepted"]), str(r190.accepted).lower() == "true")
compare("file 190, τ 2.5: signed error (pp)", (ob.loc[FILE_190, "est"] - ob.loc[FILE_190, "ref"]) * 100, r190.signed_error_pp)

lines += ["", f"All match: {'yes' if ok else 'NO'}."]
(D / "check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
sys.stdout.reconfigure(errors="replace")
print("\n".join(lines))
raise SystemExit(0 if ok else 1)
