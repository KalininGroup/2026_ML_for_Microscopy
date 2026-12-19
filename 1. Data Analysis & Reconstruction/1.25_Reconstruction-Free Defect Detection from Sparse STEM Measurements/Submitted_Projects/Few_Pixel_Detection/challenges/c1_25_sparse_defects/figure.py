"""The aimed beam, two figures from results/study.json and results/beam_width.json: dose.png (quality against dose) and drift.png (quality against shift, drift and beam error). python figure.py"""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; T = json.load(open(H / "results/study.json")); get = lambda n: sorted((r for r in T if r["name"] == n), key=lambda r: r["q"])
INK, GREY, BLUE, ORANGE, GREEN, YELLOW, PINK = "#191919", "#666666", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c8c8c8", "xtick.color": GREY, "ytick.color": GREY, "axes.labelcolor": GREY})


def clean(a): a.spines[["top", "right", "left"]].set_visible(False); a.grid(axis="y", color="#e6e6e6", lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
def line(a, R, x, c, m, name, ls="-"):
    X = [x(r) for r in R]; a.plot(X, [r["f1"] for r in R], ls, color=c, marker=m, ms=6, lw=2, mec="white", mew=.8, label=name); a.fill_between(X, [r["lo"] for r in R], [r["hi"] for r in R], color=c, alpha=.15, lw=0)


W = {r["name"]: r["dose_on_selenium"] for r in json.load(open(H / "results/beam_width.json"))}      # study.json counted the dose with a beam 121 pm wide; here 100 pm, and the range 73 to 121 pm
full = get("full"); aim = get("aimed")[0]; aim["atoms"] = W["aimed"]["100"]; fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.9), dpi=140, sharey=True)
for a, key, title, lab in ((ax[0], "share", "All the electrons", "electrons spent on the image, % of the full scan"), (ax[1], "atoms", "Electrons on the selenium sites only", "mean dose at a selenium site, % of the full scan\n(star: beam 100 pm wide, assumed; bar: 73 to 121 pm)")):
    x = lambda r: 100 * r[key]
    line(a, get("network-random"), x, YELLOW, "D", "random pixels, network"); line(a, get("uniform-fast") + full, x, GREEN, "^", "fast scan of every pixel"); line(a, get("uniform-even") + full, x, ORANGE, "s", "evenly spread pixels"); line(a, get("uniform-random") + full, x, "#8a8a8a", "o", "random pixels")
    v = get("visits to random places"); line(a, v, x, PINK, "v", "same visits, random places", "--")
    a.errorbar([x(aim)], [aim["f1"]], [[aim["f1"] - aim["lo"]], [aim["hi"] - aim["f1"]]], fmt="*", ms=19, color=BLUE, mec="white", ecolor=BLUE, label="aimed beam (chooses its pixels)", zorder=5)
    if key == "atoms": a.plot([100 * W["aimed"]["121"], 100 * W["aimed"]["73"]], [aim["f1"]] * 2, color=BLUE, lw=5, alpha=.45, solid_capstyle="butt", zorder=4)
    a.axhline(aim["f1"], color=BLUE, lw=.8, ls=":")
    a.annotate(f"{x(aim):.1f} %" if x(aim) < 10 else f"{x(aim):.0f} %", (x(aim), aim["f1"]), (0, 13), textcoords="offset points", ha="center", color=BLUE, fontweight="bold"); a.set_xscale("log"); a.set_xticks([2, 5, 10, 25, 50, 100], ["2", "5", "10", "25", "50", "100"]); a.minorticks_off(); a.set_ylim(0, 1.05); a.set_title(title, loc="left", color=INK, fontsize=11); a.set_xlabel(lab); clean(a)
ax[0].set_ylabel("F1 of the defects (1 = perfect)"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", fontsize=9, labelcolor=INK); fig.tight_layout(rect=(0, .1, 1, 1)); fig.savefig(H / "dose.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.6), dpi=140, sharey=True, gridspec_kw=dict(width_ratios=[1, 1.35, .8])); q = lambda r: r["q"]
for a, n in ((ax[0], "step"), (ax[1], "rate")): line(a, get(f"{n} corrected"), q, BLUE, "o", "shift measured and corrected"); line(a, (get("aimed") if n == "step" else []) + get(f"{n} blind"), q, ORANGE, "s", "not corrected")
line(ax[1], get("slow-jump rate corrected"), q, "#0c3566", "D", "corrected, but each jump takes 1 ms", "--")
line(ax[2], get("aimed") + get("jitter"), q, GREY, "^", "random error of each landing")
ax[0].set_xlabel("sudden shift between the passes, pm"); ax[1].set_xlabel("steady drift, pm per second (logarithmic)"); ax[2].set_xlabel("random error of each landing, pm per axis"); ax[1].set_xscale("log"); ax[1].set_xticks([5, 10, 20, 50, 100, 200, 500], ["5", "10", "20", "50", "100", "200", "500"]); ax[1].minorticks_off()
for lo, hi, t, y in ((10, 20, "good\nstages", 1.07), (30, 75, "cooling holders", 1.07), (100, 200, "followed by\natomic lock-on", 1.07)): ax[1].axvspan(lo, hi, color="#9cc4f0", alpha=.22, lw=0); ax[1].text((lo * hi) ** .5, y, t, ha="center", va="center", fontsize=7.5, color=GREY)
for a, t in zip(ax, ("Shift", "Drift", "Beam placement")): a.set_title(t, loc="left", color=INK, fontsize=11); a.set_ylim(0, 1.15); a.set_yticks(np.arange(0, 1.1, .2)); clean(a)
ax[0].set_ylabel("F1 of the defects (1 = perfect)"); fig.legend(*ax[1].get_legend_handles_labels(), frameon=False, ncol=3, fontsize=9, loc="lower center", labelcolor=INK); fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(H / "drift.png")
