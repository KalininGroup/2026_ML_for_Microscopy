import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, YELLOW, MAG, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9c9c9c", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#d0d0d0", "xtick.color": MUTED, "ytick.color": MUTED})
def clean(ax):
    ax.grid(axis="y", color="#ececec"); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
# ---- Fig 4: phase-resolved error budget (cheap image) by specimen and kV
df = pd.read_csv("budget.csv"); df = df[df.dwell == "low"]
groups = [("FN_carbide", "Carbide missed", GRAY), ("FP_fresh_martensite", "Fresh martensite counted", BLUE),
          ("FP_retained_austenite", "Retained austenite counted", ORANGE), ("FP_temp_mart+SC", "Tempered martensite (+SC) counted", AQUA),
          ("FP_temp_mart", "Tempered martensite counted", YELLOW), ("FP_sec_carbide", "Secondary carbide counted", MAG)]
specs = [("AsCast", "As-cast"), ("Q980_0h_WC", "980 °C, 0 h, water quench"), ("Q980_9h_AC", "980 °C, 9 h, air cool")]
fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
for ax, (s, title) in zip(axs, specs):
    clean(ax); g = df[df["sample"] == s].groupby("kV").mean(numeric_only=True)
    x = np.arange(3); bottom = np.zeros(3)
    for col, lab, c in groups:
        v = g[col].reindex([5, 10, 20]).fillna(0).values
        ax.bar(x, v, 0.6, bottom=bottom, color=c, edgecolor="white", lw=1.5, label=lab); bottom += v
    sg = g["signed"].reindex([5, 10, 20]).values
    for i, (b, s_) in enumerate(zip(bottom, sg)):
        ax.text(i, b + 0.8, f"net {s_:+.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["5 kV", "10 kV", "20 kV"]); ax.set_title(title, loc="left", fontsize=10.5, color=INK)
axs[0].set_ylabel("Pixels wrong, % of image (cheap image)")
axs[0].legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle("Where carbide-fraction errors come from: expert seven-class audit, 3 microscopes", x=0.01, ha="left", fontsize=12, color=INK)
fig.text(0.01, 0.01, "Bars: pixel disagreement split by the expert class involved. 'net' = signed fraction error; missed and extra pixels partly cancel.", fontsize=8, color=MUTED)
plt.tight_layout(rect=(0, 0.04, 1, 0.95)); plt.savefig("figs/fig4_error_budget.png", dpi=160); plt.close()

# ---- Fig 5: four outcomes, official replay and development start at 20 kV
O = json.load(open("ctrl_official.json"))["official"]
import importlib, v3lib
def four(rows):
    acc = [r for r in rows if r["accepted"]]; ab = [r for r in rows if not r["accepted"]]
    return [sum(r["err"] <= 5 for r in acc), sum(r["err"] > 5 for r in acc), sum(r["err"] > 5 for r in ab), sum(r["err"] <= 5 for r in ab)]
cases = [("Official replay: cheap image, accept all", four(O["cheap image (E1v), accept all"])),
         ("Official replay: controller, accept/abstain (1x)", four(O["controller: accept/abstain"])),
         ("Official replay: controller + dwell (12.7x)", four(O["controller: + dwell"]))]
import robust as R
base = R.base
cases += [("Development, start 20 kV: accept all (1x)", four([dict(r, accepted=True) for r in base])),
          ("Development, start 20 kV: acceptance test (1x)", four(base))]
fig, ax = plt.subplots(figsize=(10, 4.2)); ax.spines[["top", "right", "left"]].set_visible(False)
cols = [AQUA, ORANGE, GRAY, "#d9d9d9"]; labs = ["Correct accept", "Wrong stop", "Justified abstain", "Unnecessary abstain"]
for i, (name, v) in enumerate(cases[::-1]):
    tot = sum(v); left = 0
    for j, (n, c) in enumerate(zip(v, cols)):
        w = n / tot * 100
        ax.barh(i, w, left=left, color=c, edgecolor="white", lw=2, label=labs[j] if i == 0 else None)
        if n: ax.text(left + w / 2, i, str(n), ha="center", va="center", fontsize=9, color=INK if c != ORANGE else "white")
        left += w
ax.set_yticks(range(len(cases))); ax.set_yticklabels([c[0] for c in cases[::-1]], fontsize=9.5); ax.set_xlabel("% of regions")
ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, 1.13)); ax.set_xlim(0, 100)
plt.tight_layout(); plt.savefig("figs/fig5_four_outcomes.png", dpi=160); plt.close()
print("ok")
