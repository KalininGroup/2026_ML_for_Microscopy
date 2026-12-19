"""Build notebooks/results.ipynb (reads saved results only: no GPU, no data download, no API key).

Usage: python notebooks/make_results_notebook.py
       jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Know when to stop · results notebook

Reads **saved results only** (everything here is versioned in the repo): no GPU, no image data, no API key.
It shows (1) the segmenter on the starter's standard evaluation, (2) the domain-shift extension with the
error-cost-coverage curve, (3) one decision trace of the Claude agent, (4) round 2, and (5) the post hoc
robustness check. Labels follow the repo: *pre-registered*, *post hoc* (designed after seeing test) and
*exploratory*. To regenerate the inputs from scratch, see the README's *Reproduce* section."""),
    code("""import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path.cwd().resolve()
while not (ROOT / "README.md").exists():
    ROOT = ROOT.parent
R = ROOT / "results"
load = lambda p: json.loads((R / p).read_text(encoding="utf-8"))
pd.set_option("display.precision", 2)"""),
    md("""## 1 · Segmenter on the starter's standard evaluation (declared primary result)
U-Net ensemble trained on the starter subset only (`subset_v1`), MAE in pp over the 12 test regions, macro over specimens.
The starter's best baseline (training mean) is 14.26 pp."""),
    code("""seg = load("seg/subset_v1/summary.json")
pd.DataFrame({"MAE (pp)": seg["test_mae_pp_by_view_macro"],
              "regions within 5 pp": seg["test_within_tol_by_view"]})"""),
    md("""## 2 · Instrument shift: error-cost-coverage
Shifted 512 px tiles (other SEMs and voltages). Utility: +1 within 5 pp, −2 wrong stop, 0 abstain, −λ·cost.
Rules calibrated on training specimens only. `high_gate@t` is **post hoc** (designed after seeing these results);
the agent points are the pre-registered Claude runs on `llm_subset`."""),
    code("""ds = load("domain_shift/subset_v1/summary.json")
ph = load("domain_shift/subset_v1/posthoc/summary.json")
ag = load("agent/subset_v1/test/summary.json")
CU, LAMS = ds["cost_unit"], ds["objective"]["lambdas"]
g = lambda r, k: r[k]["mean"] if isinstance(r[k], dict) else r[k]

rows = []
for key in ("shifted", "llm_subset"):
    res = ds["sets"][key]
    for pol in ("always_low", "always_high", "rule_policy@0.1", "calibrated_rule@0.1", "random_matched@0.1", "oracle_view"):
        r = res[pol]
        rows.append({"set": key, "policy": pol, "U@0.1": g(r, "utility@0.1"), "coverage": g(r, "coverage"),
                     "MAE accepted (pp)": g(r, "mae_pp"), "wrong stops": g(r, "wrong_stop_fraction_of_all")})
    r = ph["sets"][key]["high_gate@0.67"]
    rows.append({"set": key, "policy": "high_gate@2/3 (post hoc)", "U@0.1": r["utility@0.1"], "coverage": r["coverage"],
                 "MAE accepted (pp)": r["mae_pp"], "wrong stops": r["wrong_stop_fraction_of_all"]})
for name, run in ag["runs"].items():
    m = run["metrics"]
    rows.append({"set": "llm_subset", "policy": "agent " + name.replace("__lam0.1__", " "), "U@0.1": m["utility@0.1"]["mean"],
                 "coverage": m["coverage"]["mean"], "MAE accepted (pp)": m["mae_pp"]["mean"],
                 "wrong stops": m["wrong_stop_fraction_of_all"]["mean"]})
pd.DataFrame(rows).set_index(["set", "policy"])"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
res, phs = ds["sets"]["llm_subset"], ph["sets"]["llm_subset"]
ax, bx = axes
for pol, col in (("calibrated_rule", "#257de0"), ("rule_policy", "#f47230"), ("random_matched", "#9c9c9c")):
    rs = [res[f"{pol}@{l}"] for l in LAMS]
    ax.plot([g(r, "cost_proxy") / CU for r in rs], [g(r, "utility@0.1") for r in rs], "-o", color=col, ms=4, label=f"{pol} (λ sweep)")
    bx.plot([g(r, "coverage") for r in rs], [g(r, "mae_pp") for r in rs], "-o", color=col, ms=4)
hs = [phs[k] for k in sorted(phs)]
ax.plot([r["cost_proxy"] / CU for r in hs], [r["utility@0.1"] for r in hs], "-s", color="#008a17", ms=4, label="high_gate@t (post hoc, t sweep)")
bx.plot([r["coverage"] for r in hs], [r["mae_pp"] for r in hs], "-s", color="#008a17", ms=4)
for pol, mk in (("always_low", "o"), ("always_high", "s"), ("oracle_view", "*")):
    r = res[pol]
    ax.scatter(g(r, "cost_proxy") / CU, g(r, "utility@0.1"), marker=mk, s=70, color="k", label=pol, zorder=3)
    bx.scatter(g(r, "coverage"), g(r, "mae_pp"), marker=mk, s=70, color="k", zorder=3)
for name, run in ag["runs"].items():
    m = run["metrics"]
    lab = "agent " + name.split("__")[0].replace("claude-", "") + " " + name.split("__")[-1]
    ax.scatter(m["cost_in_C"]["mean"], m["utility@0.1"]["mean"], marker="D", s=40, label=lab, zorder=4)
    bx.scatter(m["coverage"]["mean"], m["mae_pp"]["mean"], marker="D", s=40, zorder=4)
ax.set(xlabel="mean cost per episode (10 µs views)", ylabel="utility @ λ=0.1", title="llm_subset (48 shifted episodes)")
bx.set(xlabel="accepted coverage", ylabel="MAE of accepted (pp)", title="error vs coverage")
bx.axhline(5, ls="--", lw=0.8, color="#666")
ax.legend(fontsize=7, frameon=False)
plt.tight_layout()"""),
    md("""## 3 · One decision trace of the Claude agent (pre-registered run, Opus 5.5, `full`)
The first episode of repetition 0, chosen by a fixed rule (not the prettiest one)."""),
    code("""rec = json.loads((R / "agent/subset_v1/test/claude-opus-5-5__lam0.1__full/rep0.jsonl").read_text(encoding="utf-8").splitlines()[0])
print(rec["roi"], "| reference", round(rec["reference_fraction"], 3))
for st in rec["trace"]:
    res = st["result"]
    short = {k: v for k, v in res.items() if k not in ("member_fractions", "image", "shape")} if isinstance(res, dict) else res
    print(f"{st['step']:2d} {st['tool']:13s} {json.dumps(st['args'])[:40]:40s} -> {json.dumps(short)[:110]}")
d = rec["decision"]
print("\\nDECISION:", d["action"], d.get("fraction"), "| error", round(rec["error_pp"], 2), "pp | U@0.1", round(rec["utility@0.1"], 2))
print("rationale:", d["rationale"])"""),
    md("""## 4 · Round 2 (pre-registered): Claude as protocol designer
Same 12 regions and 48 tiles as round 1, each under a different instrument condition."""),
    code("""r2 = load("round2/summary__round2_subset.json")["policies"]
rows = []
for k, v in r2.items():
    if k.endswith("__per_run") or v is None:
        continue
    gv = lambda key: v[key]["mean"] if isinstance(v.get(key), dict) else v.get(key)
    rows.append({"policy": k, "U@0.1": gv("utility@0.1"), "coverage": gv("coverage"), "wrong stops": gv("wrong_stop_rate")})
pd.DataFrame(rows).set_index("policy").sort_values("U@0.1", ascending=False)"""),
    md("""## 5 · Robustness of `high_gate@2/3` vs `always_high` (post hoc, 2026-12-17)
Bootstrap over regions (within specimen), per microscope, and other wrong-stop penalties. Produced by
`eval/posthoc/robustness.py` from saved per-episode results."""),
    code("""rb = load("posthoc/robustness.json")
rows = []
for name, s in rb["sets"].items():
    gp = s["gap@pen2"]
    rows.append({"set": name, "gap": gp["gap"], "CI95 low": gp["ci95"][0], "CI95 high": gp["ci95"][1],
                 "gap without VEGA3": s["without_VEGA3"]["gap"],
                 **{f"gap, penalty -{p}": s["penalty"][p]["gap"] for p in ("1", "2", "3")},
                 "wrong stops avoided": s["counts"]["wrong_stops_avoided"], "correct rejected": s["counts"]["correct_rejected"]})
pd.DataFrame(rows).set_index("set")"""),
    code("""pd.DataFrame({sem: {"n": v["n"], "always_high": v["always_high"], "high_gate": v["high_gate"],
                     "always_high wrong-stop rate": v["always_high_wrong_rate"]}
              for sem, v in rb["sets"]["all shifted (496)"]["per_sem"].items()}).T"""),
    code("""rb["agent_vision"]"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("results.ipynb")
nbf.write(nb, out)
print("wrote", out)
