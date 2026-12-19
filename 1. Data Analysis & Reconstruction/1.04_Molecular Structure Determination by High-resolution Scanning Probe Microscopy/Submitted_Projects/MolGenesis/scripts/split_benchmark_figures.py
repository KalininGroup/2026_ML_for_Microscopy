"""Figures for scripts/split_benchmark.py.   python scripts/split_benchmark_figures.py <dir with split_benchmark.json> <figure dir>"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
R = json.loads((src / "split_benchmark.json").read_text()); curve = json.loads((src / "split_benchmark_curve.json").read_text())
INK, BLUE, ORANGE, GREY = "#1f2933", "#2563a8", "#c2571a", "#8a94a0"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

# 1. accuracy by band
B = [b for b in R["bands"] if b["factor"] != "side group"] ; S = [b for b in R["bands"] if b["factor"] == "side group"]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 6.6), gridspec_kw=dict(width_ratios=[1.45, 1]))
def dots(a, rows, title):
    y, labels, last = 0, [], None; ys = []
    for b in rows:
        if b["factor"] != last and last is not None: y += .7
        last = b["factor"]; ys.append(y); labels.append(f"{b['factor']}: {b['band']}  (n={b['n_stacks']})" if len({r['factor'] for r in rows}) > 1 else f"{b['band']}  (n={b['n_stacks']})"); y += 1
    for yy, b in zip(ys, rows):
        a.plot([100 * b["ci95"][0], 100 * b["ci95"][1]], [yy, yy], color=BLUE, lw=2, solid_capstyle="round"); a.plot(100 * b["top1"], yy, "o", color=BLUE, ms=6)
        a.text(101.5, yy, f"{100*b['top1']:.0f}", va="center", fontsize=9)
    a.axvline(100 * R["overall_top1"], color=GREY, ls="--", lw=1); a.set_yticks(ys); a.set_yticklabels(labels, fontsize=8.5); a.invert_yaxis(); a.set_xlim(55, 106)
    a.set_xlabel("top pick right, %  (line = 95 % interval)"); a.set_title(title, loc="left", fontsize=11)
dots(ax[0], B, f"Where the benchmark is hard (dashed: overall {100*R['overall_top1']:.0f} %)"); dots(ax[1], sorted(S, key=lambda b: b["top1"]), "By side group")
fig.suptitle(f"Accuracy by difficulty band: {R['n_stacks']} simulated image stacks of {R['n_molecules']} molecules", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(out / "difficulty_bands.png", dpi=150); plt.close(fig)

# 2. splits
SP = R["splits"]; names = [s["split"] for s in SP]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
for i, s in enumerate(SP):
    ax[0].plot([i, i], [100 * s["learned_ci95"][0], 100 * s["learned_ci95"][1]], color=BLUE, lw=2); ax[0].plot(i, 100 * s["learned_top1_test"], "o", color=BLUE, ms=7)
    ax[0].plot(i - .18, 100 * s["learned_top1_train"], "s", color=GREY, ms=5); ax[0].text(i + .1, 100 * s["learned_top1_test"] + .4, f"{100*s['learned_top1_test']:.0f}", fontsize=9)
    ax[1].plot([i, i], [100 * s["gap_ci95"][0], 100 * s["gap_ci95"][1]], color=ORANGE, lw=2); ax[1].plot(i, 100 * s["calibration_gap"], "o", color=ORANGE, ms=7)
ax[0].axhline(100 * R["overall_top1"], color=GREY, ls="--", lw=1); ax[0].text(len(SP) - .5, 100 * R["overall_top1"] + .4, "untrained stage", ha="right", fontsize=8.5, color=GREY)
ax[0].set_ylim(60, 95); ax[0].set_ylabel("top-1 on held-out part, %"); ax[0].set_title("Trained ranker: test (dot), train (grey square)", loc="left", fontsize=11)
ax[1].axhline(0, color=GREY, lw=1); ax[1].set_ylim(-10, 10); ax[1].set_ylabel("stated minus observed, points"); ax[1].set_title("Confidence: calibration gap on held-out part", loc="left", fontsize=11)
for a in ax: a.set_xticks(range(len(SP))); a.set_xticklabels([n.replace("-", "\n") for n in names], fontsize=9)
fig.suptitle("Six ways to split the molecules: harder splits cost at most about 2 points", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(out / "split_comparison.png", dpi=150); plt.close(fig)

# 3. reliability and risk-coverage
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
rel = R["reliability_core_split"]; ax[0].plot([0, 100], [0, 100], color=GREY, ls="--", lw=1)
for r in rel:
    ax[0].plot([100 * r["mean_stated"]] * 2, [100 * r["ci95"][0], 100 * r["ci95"][1]], color=BLUE, lw=2); ax[0].plot(100 * r["mean_stated"], 100 * r["observed"], "o", color=BLUE, ms=7)
    ax[0].text(100 * r["mean_stated"] + 1.5, 100 * r["observed"] - 4, f"n={r['n']}", fontsize=8.5)
ax[0].set_xlim(20, 102); ax[0].set_ylim(20, 102); ax[0].set_xlabel("stated confidence, %"); ax[0].set_ylabel("share actually right, %"); ax[0].set_title("Does stated confidence come true? (on the dashed line = yes)", loc="left", fontsize=11)
ax[1].plot([100 * c["coverage"] for c in curve], [100 * c["error"] for c in curve], color=BLUE, lw=2)
for r in R["risk_coverage_core_split"]:
    ax[1].plot([100 * r["coverage"]] * 2, [100 * r["ci95"][0], 100 * r["ci95"][1]], color=ORANGE, lw=2); ax[1].text(100 * r["coverage"] - 1, 100 * r["ci95"][1] + .8, f"{100*r['error']:.0f} %", ha="right", fontsize=9)
ax[1].set_xlabel("share of stacks answered, most confident first, %"); ax[1].set_ylabel("error among those answered, %"); ax[1].set_ylim(-0.5, 22); ax[1].set_title("Answer only when sure: error against coverage", loc="left", fontsize=11)
fig.suptitle("Calibration and selective answering, whole core families held out (simulated images)", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(out / "reliability_risk_coverage.png", dpi=150); plt.close(fig)
print("wrote 3 figures to", out)
