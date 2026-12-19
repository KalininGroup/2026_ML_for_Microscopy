"""E16: recompute the headline from the saved fractions with plain pandas, and compare.

    .venv/Scripts/python.exe -I scripts/e16_check.py      # writes results/e16_shells/check.md

Imports nothing from src/ours or the E12/E15/E16 scripts. Recomputes (1) the verdict numbers of the fixed
reading in logs/e16_choices_before_run.md from results/e16_shells/e1_roi_results.csv and
results/e1_seeds012/roi_results.csv, compared with results/e16_shells/numbers.json; (2) the E12 headline at
τ = 2.5 pp from results/e16_shells/{heldout.csv, other_roi_results.csv, fused_pairs.csv} and
data/processed/index.json, compared with results/e16_shells/sweep.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAU, TOL = 2.5, 5.0
OVERVIEWS = {"Q980_9h_AC_Overview_Nital": -4.69, "Q980_9h_AC_Overview_Vilella": -4.00}

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(ROOT / "results/e16_shells"))
D = Path(ap.parse_args().dir)
if D.resolve() != (ROOT / "results/e16_shells").resolve() and D.resolve().is_relative_to((ROOT / "results").resolve()):
    raise SystemExit(f"refusing {D}: E16 writes only to results/e16_shells")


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


lines = ["# E16: independent recomputation of the headline", "",
         "`scripts/e16_check.py`: plain pandas from the saved fractions; imports nothing from `src/ours` or the "
         "E12/E15/E16 scripts.", "", "| Quantity | Recomputed | Saved | Match |", "|---|---|---|---|"]
ok = True


def compare(name, v, saved):
    global ok
    if isinstance(v, str) or isinstance(v, bool):
        same = v == saved
        lines.append(f"| {name} | {v} | {saved} | {'yes' if same else 'NO'} |")
    else:
        same = abs(float(v) - float(saved)) < 1e-9
        lines.append(f"| {name} | {float(v):.4f} | {float(saved):.4f} | {'yes' if same else 'NO'} |")
    ok &= same


# 1. the fixed reading
e = pd.read_csv(D / "e1_roi_results.csv")
s = pd.read_csv(ROOT / "results/e1_seeds012/roi_results.csv")
f16, f0 = e[e.view == "bse_low"], s[(s.view == "bse_low") & s.seed.isin([0, 1, 2])]
mean16 = f16.error_pp.mean()
ov = f16[f16.roi.isin(list(OVERVIEWS))].groupby("roi").signed_error_pp.mean()
diff = (f16.groupby("roi").error_pp.mean() - f0.groupby("roi").error_pp.mean()).drop(list(OVERVIEWS))
c1, c2, c3 = mean16 < 3.09, all(abs(ov[r]) < abs(v) for r, v in OVERVIEWS.items()), bool((diff <= 2.0).all())
word = "helped" if (c1 and c2 and c3) else ("did not help" if not (c1 or c2) else "mixed")
n = json.loads((D / "numbers.json").read_text(encoding="utf-8"))["verdict"]
compare("mean fast BSE error, 36 rows (pp)", mean16, n["mean_fast_bse_pp"])
for r in OVERVIEWS:
    compare(f"{r}, three-seed mean signed (pp)", ov[r], n["overview_pp"][r])
compare("largest increase of another field's mean error (pp)", diff.max(), n["largest_worsening_pp"])
compare("verdict", word, n["verdict"])

# 2. E12 at τ = 2.5 pp
regions = {r["roi"]: r for r in json.loads((ROOT / "data/processed/index.json").read_text())["regions"]}
h = pd.read_csv(D / "heldout.csv")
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
other = {g: {"wrong_accepts": int(d.wrong.sum()), "coverage": d.accepted.mean(), "mae_all_pp": d.err.mean(),
             "n": len(d)} for g, d in groups.items()}
sw = pd.read_csv(D / "sweep.csv")
for set_name, group, vals in [("main", "all", main)] + [("other_fast_bse", g, v) for g, v in other.items()]:
    row = sw[(sw.set == set_name) & (sw.group == group) & (sw.tau_pp == TAU)].iloc[0]
    for k, v in vals.items():
        compare(f"E12 τ 2.5, {set_name} {group}: {k}", v, row[k])
lines += ["", f"All match: {'yes' if ok else 'NO'}."]
(D / "check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
sys.stdout.reconfigure(errors="replace")
print("\n".join(lines))
raise SystemExit(0 if ok else 1)
