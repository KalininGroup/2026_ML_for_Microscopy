"""Figure: agent utility@0.1 (mean and range over 3 repetitions) versus the controls in llm_subset."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--config", default="subset_v1"); a = ap.parse_args()
S = json.loads((ROOT / f"results/agent/{a.config}/test/summary.json").read_text())
rows = []
for n, r in S["runs"].items():
    m = r["metrics"]["utility@0.1"]
    rows.append((n.replace("__lam0.1", "").replace("claude-", ""), m["mean"], m["min"], m["max"], "#257de0"))
for p, v in S["baselines_llm_subset"].items():
    rows.append((p, v["utility@0.1"], None, None, "#008a17" if p == "oracle_view" else "#9c9c9c"))
if "posthoc_DESIGNED_AFTER_TEST" in S:
    rows.append(("high_gate@0.67 (POST HOC)", S["posthoc_DESIGNED_AFTER_TEST"]["high_gate@0.67"], None, None, "#f47230"))
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.2))
for i, (lab, m, lo, hi, col) in enumerate(rows):
    ax.barh(i, m, color=col, height=0.6)
    if lo is not None:
        ax.plot([lo, hi], [i, i], color="#191919", lw=1.5)
    ax.text((max(m, hi) if hi is not None else m) + 0.01 if m >= 0 else m - 0.01, i, f"{m:+.2f}", va="center", ha="left" if m >= 0 else "right", fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
ax.axvline(S["prereg_bar"], color="#b00020", ls="--", lw=1)
ax.text(S["prereg_bar"], -0.9, " pre-registered bar", color="#b00020", fontsize=8)
ax.axvline(0, color="#666666", lw=0.8)
ax.set_xlabel("mean utility @λ=0.1 (macro per specimen); black bar = range over 3 repetitions")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title(f"LLM agent on llm_subset (48 ep. with instrument change) · {a.config}", loc="left", fontsize=10)
fig.tight_layout()
out = ROOT / f"figures/agent_{a.config}.png"; fig.savefig(out, dpi=130); print(out)
