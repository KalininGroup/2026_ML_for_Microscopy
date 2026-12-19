"""Attach a calibrated probability to the top-ranked structure of each experimental field.

    python scripts/experimental_confidence.py ResolveFusion/fusion_results docs/confidence_results

Reads ranks.csv (every candidate's score for every experimental field) and predictions.csv (the synthetic benchmark).
For the selected stage, the lead of the first candidate over the second is converted to P(top pick is right) with the
model fitted on the benchmark's calibration families (scripts/open_set_confidence.py), at three assumed chances pi
that the true molecule is in the 192-graph library. Also reports how sure we can be of the core family and of the
side group alone, by pooling: P(family) is approximated by the same curve applied to the lead of the best candidate
over the best candidate from a DIFFERENT family (and likewise for side group).

Caveat that matters: the curve was calibrated on simulated queries. Experimental images are harder than the benchmark's
stress settings in ways it does not model, so read these as upper bounds. The two labelled controls are the only check.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd

spec = importlib.util.spec_from_file_location("osc", Path(__file__).resolve().parent / "open_set_confidence.py"); osc = importlib.util.module_from_spec(spec); spec.loader.exec_module(osc)
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
stage = json.loads((src / "model.json").read_text()).get("selected", "Independent")
pred = pd.read_csv(src / "predictions.csv"); cal = pred[(pred.stage == stage) & (pred.split == "cal")]
model = osc.fit_stage(cal)
ranks = pd.read_csv(src / "ranks.csv", dtype={"field": str})
KNOWN = {"H2Pc": "H2Pc_ref", "PTCDA": "PTCDA_ref", "repeat": "H2Pc_ref"}
rows = []
for field, g in ranks.groupby("field", sort=False):
    g = g.sort_values(stage, ascending=False).reset_index(drop=True)
    top = g.iloc[0]; lead = float(top[stage] - g.iloc[1][stage])
    other_core = g[g.core != top.core]; other_side = g[g.side != top.side]
    lead_core = float(top[stage] - other_core.iloc[0][stage]) if len(other_core) else np.nan
    lead_side = float(top[stage] - other_side.iloc[0][stage]) if len(other_side) else np.nan
    r = dict(field=field, top=top.candidate, core=top.core, side=top.side, runner_up=g.iloc[1].candidate, lead=lead)
    for pi in (1.0, 0.75, 0.5):
        r[f"p_exact_pi{pi}"] = float(osc.p_right(model, np.array([lead]), pi)[0])
    r["p_core_pi1_approx"] = float(osc.p_right(model, np.array([lead_core]), 1.0)[0]) if np.isfinite(lead_core) else None
    r["p_side_pi1_approx"] = float(osc.p_right(model, np.array([lead_side]), 1.0)[0]) if np.isfinite(lead_side) else None
    if field in KNOWN:
        r["known"] = KNOWN[field]; r["known_rank"] = int(g.index[g.candidate == KNOWN[field]][0]) + 1
    rows.append(r)
d = pd.DataFrame(rows); d.to_csv(out / "experimental_confidence.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("stage:", stage); print(d.round(3).to_string(index=False))
