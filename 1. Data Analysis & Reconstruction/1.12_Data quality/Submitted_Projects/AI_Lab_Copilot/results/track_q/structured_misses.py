"""Figure and numbers: where the one-scan prediction misses the repeat scan on simulated structured samples.
Reads the rows of `copilot.quality.repeat_bench` (axis "grid": sensor noise x gain x line rate), runs no simulation.
conda run -n microhack python results/track_q/structured_misses.py <pairs.csv> <out.png>"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, GREY = "#191919", "#666666"
d = pd.read_csv(sys.argv[1])
bands = [c[5:] for c in d.columns if c.startswith("meas_")]
d = d[(d["cls"] == "structured") & (d["axis"] == "grid")].copy()
meas, pred, true = (d[[f"{k}_{b}" for b in bands]].to_numpy() for k in ("meas", "pred", "true"))
dev = pred - meas
worst = np.abs(dev) >= np.percentile(np.abs(dev), 90)      # one entry per pair and detail size
d["worst"], d["meas"], d["pred"], d["true"] = worst.sum(1), meas.mean(1), pred.mean(1), true.mean(1)
d["noise"] = (d["sensor_pm_rthz"] / d["sensor_pm_rthz"].median()).round(3)

n = worst.sum()
print(f"{len(d)} pairs, {worst.size} values, worst tenth {n} (off by {np.abs(dev)[worst].min():.2f} or more), "
      f"prediction too low in {(dev[worst] < 0).mean():.1%}")
for c in ("Ki", "line_rate_hz", "noise"):
    print(f"share of the worst tenth by {c}:", (d.groupby(c)["worst"].sum() / n).round(3).to_dict())
some = worst.any(1)
lost = d["lost"] > 0.01
print(f"worst-tenth values in scans with the tip off the surface in more than 1 % of the pixels: "
      f"{d['worst'][lost].sum() / n:.1%} (such scans: {lost.mean():.1%} of all; {some.sum()} scans hold a worst value)")
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 99)):           # line rate / Ki * 1000
    q = d[(r := d["line_rate_hz"] / d["Ki"] * 1000).gt(lo) & r.le(hi)]
    x, y = q["pred"], q["meas"]
    print(f"line rate / gain {lo}-{hi}: n {len(q)}, measured {y.mean():.2f}, predicted {x.mean():.2f}, truth {q['true'].mean():.2f}")

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
fig, axes = plt.subplots(1, 4, figsize=(13, 5.2), sharey=True)
series = (("meas", "#2a78d6", "o", "Second scan agrees with the first (measured)"),
          ("pred", "#eb6834", "s", "What one scan predicts for that"),
          ("true", "#1baf7a", "^", "Scan agrees with the true image (known in simulation only)"))
names = ("Very slow feedback", "Slow feedback", "Fast feedback", "Very fast feedback")
for ax, (ki, q), name in zip(axes, d.groupby("Ki"), names):
    for key, color, marker, label in series:
        m = q.groupby("line_rate_hz")[key].mean()
        ax.plot(range(len(m)), m, color=color, marker=marker, ms=8, lw=2, label=label, mec="white", mew=1.2)
    ax.set_xticks(range(4), [f"{v:g}" for v in m.index])
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{name}\n(gain {ki:g})", fontsize=11, color=INK)
    ax.set_xlabel("Scan speed, lines per second")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_ylabel("Agreement (1 = identical)")
fig.suptitle("With slow feedback and fast scanning, two scans repeat the same wrong image", x=0.01, ha="left",
             fontsize=14, weight="bold")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.004, 0.94), ncol=3, frameon=False)
fig.text(0.01, 0.012, "Simulation, structured samples, 1600 scan pairs. Each point: mean of 100 pairs (20 surfaces, 5 noise "
         "levels) over all detail sizes. Numbers from the job's own rows, not independently rerun.", fontsize=9, color=GREY)
fig.tight_layout(rect=(0, 0.035, 1, 0.96))
fig.savefig(sys.argv[2], dpi=150)
