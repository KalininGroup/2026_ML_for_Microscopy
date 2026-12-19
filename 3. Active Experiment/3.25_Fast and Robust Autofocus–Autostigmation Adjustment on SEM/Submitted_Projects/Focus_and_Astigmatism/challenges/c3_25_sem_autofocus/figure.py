"""result.png from by_field.csv (numbers copied from the logs of official.sh, days.sh and the kit's run_cv5.py) and results/line_search_by_field.csv. python figure.py"""
import csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = list(csv.DictReader(open("by_field.csv"))); x = [int(r["field"]) for r in R]
col = lambda k: [100 * float(r[k]) for r in R]
day2 = [(a + b) / 2 for a, b in zip(col("dayout_seed0_exact"), col("dayout_seed1_exact"))]
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#999999", "text.color": "#191919", "axes.labelcolor": "#191919"})
line = [100 * float(r["line_exact"]) for r in csv.DictReader(open("results/line_search_by_field.csv"))]
f, ax = plt.subplots(figsize=(12, 5.2), dpi=110)
first = {}
for k, r in zip(x, R): first.setdefault(r["day"], []).append(k)
for i, (d, ks) in enumerate(first.items()):
    if i % 2 == 0: ax.axvspan(ks[0] - .5, ks[-1] + .5, color="#f3f3f3", lw=0)
    ax.text(sum(ks) / len(ks), 108, f"{d}", ha="center", color="#666666", fontsize=10)
ax.text(.2, 108, "day", ha="right", color="#666666", fontsize=10)
ax.scatter([k + .22 for k in x], col("rl_agent_exact"), s=46, marker="s", color="#f47230", edgecolor="white", lw=1, label="Authors' reinforcement-learning agent, fields never seen")
ax.scatter([k + .22 for k in x], line, s=40, marker="D", facecolor="none", edgecolor="#555555", lw=1.2, label="Line search of the kit, not trained")
ax.scatter([k - .22 for k in x], day2, s=62, marker="^", color="#00b894", edgecolor="white", lw=1, label="Ours, whole acquisition day never seen (mean of two trainings)")
ax.scatter(x, col("ours_exact"), s=62, color="#257de0", edgecolor="white", lw=1, label="Ours, fields never seen", zorder=3)
ax.set(xlim=(.3, 40.7), ylim=(-4, 114), xticks=x, xlabel="field of view (grey and white bands: acquisition days, 2026)", ylabel="starts that end exactly\non the expert's setting (%)", yticks=range(0, 101, 20))
ax.tick_params(axis="x", labelsize=8.5, length=0); ax.tick_params(axis="y", length=0); ax.grid(axis="y", color="#dddddd", lw=.7); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
f.legend(loc="lower center", ncol=1, frameon=False, fontsize=10.5, bbox_to_anchor=(.5, -.02)); f.tight_layout(rect=(0, .18, 1, 1)); f.savefig("result.png", facecolor="white")
