# Figure 1: aligned episodes (of 12) vs source size, from exp26. x positions evenly spaced, labeled in Angstrom.
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

src = [0, 0.5, 1, 2, 5]
rows = [([12, 10, 1, 0, 0], src, "#257de0", "o"),
        ([6, 9, 0, 0, 0], src, "#f47230", "s"),
        ([12, 3, 0], [1, 2, 5], "#00b894", "^")]
x = {s: i for i, s in enumerate(src)}
fig, ax = plt.subplots(figsize=(7, 4.2))
for a, s, col, m in rows:
    ax.plot([x[v] for v in s], a, color=col, lw=2, marker=m, ms=8, mec="white", mew=2, zorder=3)
ax.text(x[0.5] + 0.12, 10.9, "5 counts/px", color="#191919", fontsize=9)
ax.text(x[0] + 0.08, 3.6, "5 counts/px,\n25 Å energy spread", color="#191919", fontsize=9)
ax.text(x[1] + 0.1, 12.4, "100 counts/px", color="#191919", fontsize=9)
ax.set_xticks(range(len(src)), [f"{s:g}" for s in src])
ax.set_xlabel("Source size, sd at the specimen (Å)", color="#666666")
ax.set_ylabel("Aligned (E ≤ 2.6), of 12 films", color="#666666")
ax.set_ylim(-0.5, 13.2); ax.set_yticks([0, 3, 6, 9, 12])
ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#bbbbbb")
ax.tick_params(colors="#666666")
ax.set_title("Ronchigram correction fails between 0.5 and 1 Å of source size at the real-data dose",
             fontsize=10, color="#191919", loc="left")
fig.text(0.01, 0.01, "Simulation (exp26): full loop, 20 images, 300-400 nm Lupini rounds, random amorphous films, one noise realization per film.",
         fontsize=7, color="#666666")
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig("align/results/fig_coherence.png", dpi=150)
plt.savefig("video/assets/fig_coherence.png", dpi=150)
