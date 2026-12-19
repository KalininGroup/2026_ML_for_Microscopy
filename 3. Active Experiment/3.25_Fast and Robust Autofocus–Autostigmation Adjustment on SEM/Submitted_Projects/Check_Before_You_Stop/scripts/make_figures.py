"""Draw the two result figures from results/ (RL values cited from Zhang et al., in preparation).
Usage: python scripts/make_figures.py"""
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path("results"); OUT = R / "figures"; OUT.mkdir(parents=True, exist_ok=True)
C = {"ours": "#257de0", "rl": "#f47230", "ls": "#00b894", "hc": "#f2a600", "mf": "#6a4ce2"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2})
RL_CV = {25: (0.661, 0.006), 50: (0.805, 0.005)}
RL_SESSION = [0.863, 0.640, 0.547, 0.747, 0.701, 0.901, 0.713]
SESS = ["03-29\n(7)", "04-03\n(6)", "08-24\n(2)", "08-27\n(2)", "10-08\n(7)", "10-29\n(7)", "10-31\n(9)", "Mean"]
def folds(split, sub, m):
    return [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f"{R}/{split}/{sub}/{m}/fold*/budget_curve.json"))]
def curve(m, bs):
    cs = folds("cv5", "methods", m); return [float(np.mean([c[str(x)]["macro"]["success"] for c in cs])) for x in bs]
def cap(split, sub, m, x):
    return [c[str(x)]["macro"]["success"] for c in folds(split, sub, m)]
b = [5, 10, 15, 20, 25, 30, 50]
fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=200); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for k in ("top", "right"): ax.spines[k].set_visible(False)
ax.plot(b, curve("hill_climb", b), color=C["hc"], lw=2, marker="o", ms=5, label="Greedy hill climbing")
ax.plot(b, curve("quadratic_line_search", b), color=C["ls"], lw=2, marker="o", ms=5, label="Quadratic line search")
ax.plot(b, curve("quadratic_line_search_verified_strict", b), color=C["ours"], lw=2.6, marker="o", ms=6, label="Line search + verified stop (ours, strict)")
if folds("cv5", "methods", "mapfost_verified_strict"):
    ax.plot(b, curve("mapfost_verified_strict", b), color=C["mf"], lw=2.6, marker="s", ms=5, label="MAPFoSt + verified stop (ours, strict)")
if folds("cv5", "methods_b25", "mapfost_adaptive_strict"):
    ax.plot([25], [float(np.mean(cap("cv5", "methods_b25", "mapfost_adaptive_strict", 25)))], marker="*", ms=15, color=C["mf"], mec="white", mew=1, ls="none", label="MAPFoSt + adaptive verified stop (25-step tuning)", zorder=6)
ax.errorbar(list(RL_CV), [v[0] for v in RL_CV.values()], yerr=[v[1] for v in RL_CV.values()], fmt="D", ms=8, color=C["rl"], mec="white", mew=1.5, capsize=3, label="RL agent (Zhang et al., in prep.)", zorder=5)
ax.set_xlabel("Step budget (micrographs per episode)"); ax.set_ylabel("Exact-optimum success rate")
ax.set_xticks(b); ax.set_ylim(0, 1); ax.set_xlim(3, 52)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
ax.set_title("5-fold CV, 40 held-out volumes", loc="left", fontsize=11, color=TXT2)
fig.tight_layout(); fig.savefig(OUT / "fig1_success_vs_budget.png"); plt.close(fig)
series = [("RL agent (Zhang et al., in prep., SI Table 5)", RL_SESSION, C["rl"]),
          ("Line search + verified stop (ours)", cap("session", "methods", "quadratic_line_search_verified_strict", 50), C["ours"])]
if folds("session", "methods", "mapfost_verified_strict"):
    series.append(("MAPFoSt + verified stop (ours)", cap("session", "methods", "mapfost_verified_strict", 50), C["mf"]))
x = np.arange(8); w = 0.8 / len(series)
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200); ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for k in ("top", "right"): ax.spines[k].set_visible(False)
for i, (lab, vals, col) in enumerate(series):
    vals = list(vals) + [float(np.mean(vals))]; xs = x - 0.4 + w * (i + 0.5)
    ax.bar(xs, vals, w * 0.92, color=col, label=lab)
    ax.text(xs[-1], vals[-1] + 0.015, f"{vals[-1]:.2f}", ha="center", fontsize=8, color=TXT2 if i == 0 else TXT)
ax.axvline(6.5, color=TXT2, lw=0.8, ls=":"); ax.set_xticks(x); ax.set_xticklabels(SESS, fontsize=9)
ax.set_xlabel("Held-out acquisition session, 2026 (volumes)"); ax.set_ylabel("Exact-optimum success, 50 steps")
ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(frameon=False, loc="upper left", fontsize=8, ncol=2)
ax.set_title("Leave-one-session-out: unseen material classes", loc="left", fontsize=11, color=TXT2)
fig.tight_layout(); fig.savefig(OUT / "fig2_session_split.png"); plt.close(fig)
print("figures written to results/figures/")
