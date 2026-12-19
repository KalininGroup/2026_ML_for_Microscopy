"""Figure from results/final_summary.json only (SIMULATION)."""
import json, os, matplotlib; matplotlib.use("Agg")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
s = json.load(open("results/final_summary.json")); names = [c for c in s if not c.startswith("_")]
planned, dose = names[:22], names[22:]
rows = planned + [None] + dose
col = {"HOLDS": "#0072B2", "DEGRADES": "#E69F00", "BREAKS": "#D55E00"}; mk = {"HOLDS": "o", "DEGRADES": "s", "BREAKS": "D"}
fig, ax = plt.subplots(figsize=(11, 10.5)); ink = "#222"
y = 0; ticks = []
for c in rows:
    y -= 1
    if c is None: ax.text(0.8, y, "dose series (added before the freeze, Amendment 1)", fontsize=9, color="#666", style="italic", va="center"); continue
    v = s[c]; w = v["word"]; m, lo, hi = v["C"]
    ax.plot([lo, hi], [y, y], color=col[w], lw=2, solid_capstyle="round", zorder=2)
    ax.plot(m, y, mk[w], color=col[w], ms=8, mec="white", mew=1.2, zorder=3)
    ax.text(260, y, f"{m:.1f} nm  {w}", va="center", fontsize=9, color=ink)
    ticks.append((y, c.replace(" dose:", ":")))
ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=8.5, color=ink)
g = s[names[0]]
for x, lab, ls in [(g["U"][0], "no correction\n(control) %.0f nm" % g["U"][0], "-"), (g["alternatives"]["a wait 10 min"]["error"][0], "wait 10 min,\nno correction %.0f nm" % g["alternatives"]["a wait 10 min"]["error"][0], "--"),
                   (g["C"][0], "correction,\nunbroken %.1f nm" % g["C"][0], ":")]:
    ax.axvline(x, color="#777", ls=ls, lw=1.2, zorder=1); ax.text(x, 0.2, lab, ha="center", va="bottom", fontsize=8.5, color="#444")
ax.set_xscale("log"); ax.set_xlim(3, 700); ax.set_ylim(y - 1, 2.2)
ax.set_xticks([3, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["3", "5", "10", "20", "50", "100", "200"])
ax.set_xlabel("Drift error left in one 512 s scan after the sensor correction, nm (mean of 40 simulated instruments, 95% interval)", fontsize=9.5, color=ink)
ax.grid(axis="x", color="#ddd", lw=.6); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("SIMULATION: the frozen correction on instruments that break its assumptions\n(scan at the start of a temperature hold, 160 cases per row)", fontsize=11, loc="left", color=ink, pad=34)
fig.text(0.01, 0.005, "HOLDS = median 10% or less of the drift left, at most 5% of cases worse than nothing, error at most 2x the unbroken one.\nBREAKS = median over 50% left, or over 25% of cases worse, or worse on average. DEGRADES = in between.\nc = fault present during calibration, a = appears after calibration. Source: results/final_summary.json", fontsize=7.5, color="#555")
plt.tight_layout(rect=(0, 0.045, 1, 1)); plt.savefig("fig_stress.png", dpi=150)
