"""Draw the figures used in the README and summaries, from data/ and results/."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detect
from contact import wavemode as W

NAMES = {"sbs_ps": "SBS-PS", "ps_ldpe_106": "PS-LDPE"}
# every figure is drawn at its printed width (7.1 in), so font sizes are the sizes on the page
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "lines.linewidth": 1})
OURS, THR = "C3", "0.45"


def arrow(a, text, xy, xytext):
    a.annotate(text, xy, xytext, textcoords="axes fraction", fontsize=7, color="0.2", ha="center",
               arrowprops=dict(arrowstyle="->", color="0.4", lw=0.7))

# 1. what the physics step does to a real curve
fig, ax = plt.subplots(2, 2, figsize=(7.1, 3.7))
for row, (name, label) in zip(ax, NAMES.items()):
    real, probe = W.load(name)
    ns = probe["samples"]
    _, free = detect.drive_stats(real["forward"], ns)
    pred = np.load(f"results/{name}_real.npz")
    i = 70
    x = real["forward"][i : i + 1]
    t = np.arange(ns) * 1e6 / probe["fm"] / ns
    raw, _ = W.remove_drive(x, free)
    force, _ = W.remove_drive(W.inverse_force(x, probe), free)
    for a, y, title, ylab in ((row[0], raw[0], "as recorded", "deflection (nm)"),
                              (row[1], force[0], "ringing removed", "relative force (nN)")):
        a.plot(t, y)
        a.axvline(np.interp(pred["forward"][i], np.arange(ns), t), color=OURS, label="contact point, ours")
        a.axvline(np.interp(pred["forward_threshold"][i], np.arange(ns), t), color=THR, ls="--",
                  label="contact point, simple threshold")
        a.set_ylabel(ylab)
        a.set_title(f"{label}: {title}")
        a.margins(y=0.12)
    a, y = row[0], raw[0]
    j = int(0.1 * ns)
    arrow(a, "leftover ringing", (t[j], y[j]), (0.17, 0.78))
    a, y = row[1], force[0]
    hi, lo = int(y.argmax()), int(y.argmin())
    arrow(a, "surface pushes back", (t[hi], y[hi]), (0.8, 0.82))
    arrow(a, "tip held,\nthen lets go", (t[lo], y[lo]), (0.88, 0.12))
for a in ax[1]:
    a.set_xlabel("time within one tap (µs)")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig("figures/ringing.png")

# 2. error against known truth
keys = ["turning_point", "threshold", "clean_threshold", "net_raw", "net_physics"]
labels = ["turning point", "simple threshold", "remove ringing,\nthen threshold", "network only",
          "remove ringing,\nthen network (ours)"]
splits = (("test", "C0", "same probe as training"), ("mismatched", "C1", "wrong probe values, 2x noise"),
          ("real_noise", "C2", "noise recorded on the instrument"), ("unseen_law", "C3", "surface type never trained on"))
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.5), sharey=True)
for a, (name, label) in zip(ax, NAMES.items()):
    j = json.load(open(f"results/{name}.json"))
    y = np.arange(len(keys))
    for off, (split, col, lab) in zip((-0.3, -0.1, 0.1, 0.3), splits):
        vals = [j[split][k]["median_nm"] for k in keys]
        a.barh(y + off, vals, 0.19, color=col, label=lab)
        for yy, v in zip(y + off, vals):
            a.text(v * 1.08, yy, f"{v:.1f}", va="center", fontsize=6)
    a.set_xscale("log")
    a.set_xlim(1, 400)
    a.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    a.minorticks_off()
    a.set_yticks(y, labels)
    a.set_title(label)
fig.supxlabel("median error in contact point (nm), shorter is better", fontsize=8, y=0.075)
ax[0].get_yticklabels()[-1].set_fontweight("bold")
ax[0].invert_yaxis()  # shared axis: ours ends up at the bottom, read top to bottom
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7,
           handlelength=1.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("figures/errors.png")

# 4. challenge 1.14
fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.0), sharex=True)
columns = (("rmse_nm", "curve error (nm)"), ("adhesion_nN_median_err", "adhesion error (relative nN)"),
           ("contact_sample_median_err", "contact point shift (samples)"))
for row, (name, label) in zip(ax, NAMES.items()):
    c = json.load(open(f"results/{name}_compress.json"))
    for method, lab, style, col in (("fourier", "every k-th point, Fourier rebuild", "o-", "C0"),
                                    ("network", "every k-th point, neural network", "x:", "C1"),
                                    ("antialias", "ideal filter, then fewer points", "s--", "C2")):
        rows = [r for r in c["rows"] if r["method"] == method and r["data_reduction"] <= 12.1]
        red = [r["data_reduction"] for r in rows]
        for a, (key, title) in zip(row, columns):
            a.plot(red, [max(r[key], 1e-3) for r in rows], style, color=col, label=lab, ms=3)
            a.set_title(f"{label}: {title}", fontsize=7.5)
            a.set_yscale("log")
            a.set_xticks([2, 4, 6, 8, 10, 12])
for a in ax[1]:
    a.set_xlabel("times fewer points")
for a in ax[:, 0]:
    a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_yticks([0.05, 0.1, 0.2, 0.5, 1] if a is ax[0, 0] else [0.05, 0.1, 0.2, 0.3])
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.text(0.99, 0.065, "lower is better; points at 0.001 are 0.001 or less", ha="right", fontsize=6.5, color="0.35")
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig("figures/compression.png")

# 5. ambiguous cases the flags catch: real curves, ringing removed
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
for a, (name, rule, title) in zip(ax, (("ps_ldpe_106b", "wide", "noisy approach: unsure"),
                                        ("ps_ldpe_106b", "disagree", "two methods disagree"),
                                        ("ps_ldpe_104", "wide", "almost no push: baseline is off"))):
    real, probe = W.load(name)
    ns = probe["samples"]
    _, free = detect.drive_stats(real["forward"], ns)
    pred = np.load(f"results/{name}_real.npz")
    hit = np.flatnonzero(pred[f"forward_flag_{rule}"])
    i = hit[len(hit) // 2]
    y, _ = W.remove_drive(W.inverse_force(real["forward"][i : i + 1], probe), free)
    t = np.arange(ns) * 1e6 / probe["fm"] / ns
    e, h = pred["forward"][i], pred["forward_half"][i]
    a.plot(t, y[0])
    a.axvspan(*np.interp([e - h, e + h], np.arange(ns), t), color=OURS, alpha=0.2, label="our 90% interval")
    a.axvline(np.interp(e, np.arange(ns), t), color=OURS, label="our contact point")
    a.axvline(np.interp(pred["forward_clean_threshold"][i], np.arange(ns), t), color=THR, ls="--",
              label="threshold after ringing removal")
    a.set_title(title)
    a.set_xlabel("time within one tap (µs)")
ax[0].set_ylabel("relative force (nN)")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("figures/flagged.png")

# 6. challenge 1.14: one curve rebuilt from a sixth of its points
import compress
real, probe = W.load("ps_ldpe_106")
ns = probe["samples"]
x = real["forward"][70:71]
idx = np.arange(0, ns, 6)
rebuilt = compress.fourier(x[:, idx], ns)
t = np.arange(ns) * 1e6 / probe["fm"] / ns
fig, a = plt.subplots(figsize=(7.1, 3.0))
a.plot(t, x[0], color="0.7", lw=3, label=f"recorded: {ns} points")
a.plot(t[idx], x[0, idx], "k.", ms=4, label=f"kept: every 6th, {len(idx)} points")
a.plot(t, rebuilt[0], color=OURS, lw=1, label="rebuilt from the kept points")
a.set_title("PS-LDPE, one tap rebuilt from a sixth of its points")
a.set_xlabel("time within one tap (\u00b5s)")
a.set_ylabel("deflection (nm)")
a.legend(frameon=False, loc="upper center")
fig.tight_layout()
fig.savefig("figures/rebuild.png")
