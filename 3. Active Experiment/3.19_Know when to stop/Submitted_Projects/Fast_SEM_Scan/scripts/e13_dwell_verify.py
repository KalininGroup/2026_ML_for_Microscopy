"""Independent check of E13's validation table: recompute it with plain pandas from validation_rows.csv
(the per-seed fractions only) and compare with validation.json. Imports nothing from the E13 scripts or src.

    .venv/Scripts/python.exe scripts/e13_dwell_verify.py     # writes results/e13_dwell/verify.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "e13_dwell"


def recompute(v: pd.DataFrame) -> dict:
    seeds, reals = (0, 1, 2), ["real_seed0", "real_seed1", "real_seed2"]
    sim_mean = pd.concat({s: v[[f"sim_seed{s}_r{k}" for k in (0, 1, 2)]].mean(axis=1) for s in seeds}, axis=1)
    real = v[reals].set_axis(list(seeds), axis=1)
    d = (sim_mean - real).abs().mean(axis=1) * 100
    rng = (real.max(axis=1) - real.min(axis=1)) * 100
    T = rng.median()
    out = {"T_median_real_range_pp": T, "median_d_pp": d.median(), "max_d_pp": d.max(),
           "median_var_ratio": v["var_ratio_mean"].median(),
           "mean_signed_diff_pp": ((sim_mean - real).mean(axis=1) * 100).mean()}
    out["criterion1_pass"] = bool(out["median_d_pp"] <= T)
    out["criterion2_pass"] = bool(0.8 <= out["median_var_ratio"] <= 1.25)
    out["pass"] = out["criterion1_pass"] and out["criterion2_pass"]
    for et, g in d.groupby(v["etchant"]):
        out[f"{et}_median_d_pp"] = g.median()
        out[f"{et}_pass"] = bool(g.median() <= T)
    out["rows_d_pp"], out["rows_range_pp"] = d, rng
    return out


def main() -> int:
    v = pd.read_csv(OUT / "validation_rows.csv")
    j = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))
    r = recompute(v)
    pairs = [(k, r[k], j[k]) for k in ("T_median_real_range_pp", "median_d_pp", "max_d_pp", "median_var_ratio",
                                       "mean_signed_diff_pp", "criterion1_pass", "criterion2_pass", "pass")]
    pairs += [(f"{et}_median_d_pp", r[f"{et}_median_d_pp"], j["groups"][et]["median_d_pp"]) for et in ("Nital", "Vilella")]
    pairs += [(f"{et}_pass", r[f"{et}_pass"], j["groups"][et]["pass"]) for et in ("Nital", "Vilella")]
    pairs += [("rows d_pp (largest abs diff)", float((r["rows_d_pp"] - v["d_pp"]).abs().max()), 0.0),
              ("rows real_range_pp (largest abs diff)", float((r["rows_range_pp"] - v["real_range_pp"]).abs().max()), 0.0)]
    bad = [p for p in pairs if (abs(p[1] - p[2]) > 1e-9 if isinstance(p[2], float) else p[1] != p[2])]
    lines = ["# E13 validation: independent recomputation", "",
             "`scripts/e13_dwell_verify.py` (plain pandas; reads only `validation_rows.csv` and `validation.json`).", "",
             "| Quantity | Recomputed | E13 script |", "|---|---|---|"]
    lines += [f"| {k} | {a:.6f} | {b:.6f} |" if isinstance(b, float) else f"| {k} | {a} | {b} |" for k, a, b in pairs]
    lines += ["", f"Result: {'all match' if not bad else 'MISMATCH: ' + ', '.join(p[0] for p in bad)} "
                  f"(floats to 1e-9)."]
    (OUT / "verify.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
