# Figures: example held-out segmentations, error vs cost, the coverage trade-off, and the risk signal.
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- settings ---
DATA = "data/processed"
RES = "results"
FIG = "figures"
DPI = 150
INK = "#222222"
MUTED = "#9a9a9a"
BLUE = "#2a6fdb"
ORANGE = "#e07b28"
GREEN = "#2e9d5b"
EXAMPLES = ["Q980_9h_AC_Detail_Vilella", "Q980_0h_WC_Overview_Nital", "AsCast_Detail_Nital"]

import os  # noqa: E402
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})
pol = json.load(open(RES + "/policy_results.json"))
pred = json.load(open(RES + "/predictions.json"))
maps = np.load(RES + "/heldout_maps.npz")
spec_of = {r["roi"]: r["specimen"] for r in json.load(open(DATA + "/index.json"))["regions"]}

# --- figure 1: three held-out regions ---
fig, ax = plt.subplots(3, 4, figsize=(10, 7.6))
for i, roi in enumerate(EXAMPLES):
    bse = np.load(DATA + "/images/" + roi + "__bse_low.npy")
    se = np.load(DATA + "/images/" + roi + "__se_low.npy")
    lab = np.load(DATA + "/labels/" + roi + ".npy")
    p = maps["bse_low+se_low__" + roi].astype(float)
    key = "%s|-|bse_low+se_low|%s" % (spec_of[roi], roi)
    est = pred[key]["fraction"]
    tru = pred[key]["truth"]
    f_b = pred["%s|-|bse_low|%s" % (spec_of[roi], roi)]["fraction"]
    f_s = pred["%s|-|se_low|%s" % (spec_of[roi], roi)]["fraction"]
    ax[i, 0].imshow(bse, cmap="gray")
    ax[i, 1].imshow(se, cmap="gray")
    ax[i, 2].imshow(lab, cmap="gray")
    ax[i, 3].imshow(p, cmap="magma", vmin=0, vmax=1)
    ax[i, 0].set_title(roi.replace("_", " ") + "\nBSE low dwell", fontsize=8)
    ax[i, 1].set_title("SE low dwell", fontsize=8)
    ax[i, 2].set_title("reference carbide mask: %.0f%%" % (100 * tru), fontsize=8)
    ax[i, 3].set_title("held-out prediction: %.0f%%\nBSE-only %.0f%%, SE-only %.0f%%"
                       % (100 * est, 100 * f_b, 100 * f_s), fontsize=8)
    for c in range(4):
        ax[i, c].axis("off")
fig.tight_layout()
fig.savefig(FIG + "/fig1_examples.png", dpi=DPI)
plt.close(fig)

# --- figure 2: error against acquisition cost ---
fig, ax = plt.subplots(figsize=(6.4, 4))
for fname, mark, lab in (("starter_fitted_summary.json", "s", "starter, fitted threshold"),
                         ("starter_otsu_summary.json", "^", "starter, Otsu")):
    st = json.load(open(RES + "/" + fname))["policies"]
    for name, m in st.items():
        if m["coverage"] < 0.999:
            continue
        ax.plot(m["cost_proxy"], m["mae_pp"], mark, color=MUTED, ms=6)
        ax.annotate(name.replace("_", " "), (m["cost_proxy"], m["mae_pp"]), fontsize=6.5,
                    color=MUTED, xytext=(4, 2), textcoords="offset points")
tab = pol["table"]
ours = [("ours model: BSE-low only", "BSE low"),
        ("ours model: BSE-low + SE-low", "BSE low + SE low"),
        ("ours model: BSE-low + SE-low + BSE-high", "+ BSE high"),
        ("ours model: all four views", "all four views"),
        ("ours model: random BSE-high upgrade (20 seeds)", "random BSE-high upgrade")]
for name, lab in ours:
    m = tab[name]
    ax.plot(m["mean_cost"], m["mae_all_pp"], "o", color=BLUE, ms=7)
    ax.annotate(lab, (m["mean_cost"], m["mae_all_pp"]), fontsize=7.5, color=BLUE,
                xytext=(5, -9), textcoords="offset points")
ax.axhline(tab["training mean"]["mae_all_pp"], color=ORANGE, lw=1, ls="--")
ax.text(4.5e5, tab["training mean"]["mae_all_pp"] + 0.3, "training mean (no image)", color=ORANGE,
        fontsize=7.5)
ax.set_xscale("log")
ax.set_xlabel("acquisition cost per region (dwell µs × pixels, starter's proxy)")
ax.set_ylabel("carbide-fraction MAE (pp), specimen held out")
ax.set_title("Grey: starter controls. Blue: this work (same 12 regions, same folds)", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig2_error_vs_cost.png", dpi=DPI)
plt.close(fig)

# --- figure 3: coverage against accepted error, the whole threshold sweep ---
fig, ax = plt.subplots(figsize=(5.4, 4))
for br, col in (("abstain", GREEN), ("upgrade", BLUE)):
    pts = [s for s in pol["sweep"] if s["branch"] == br and s["mae_accepted_pp"] is not None]
    ax.plot([s["coverage"] for s in pts], [s["mae_accepted_pp"] for s in pts], "-o", ms=3,
            color=col, label="disagree -> " + br)
m = tab["ours: agree-or-upgrade (abstain)"]
ax.plot(m["coverage"], m["mae_accepted_pp"], "*", color=ORANGE, ms=14,
        label="operating point chosen on training specimens")
ax.axhline(tab["ours model: BSE-low + SE-low"]["mae_all_pp"], color=MUTED, ls=":", lw=1)
ax.set_xlabel("accepted coverage (fraction of regions reported)")
ax.set_ylabel("MAE of accepted regions (pp)")
ax.legend(frameon=False, fontsize=7.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig3_coverage_tradeoff.png", dpi=DPI)
plt.close(fig)

# --- figure 4: detector disagreement as a risk signal ---
fig, ax = plt.subplots(figsize=(4.8, 3.8))
for scope, col, lab in (("inner", MUTED, "training folds (cross-fitted)"),
                        ("-", BLUE, "held-out specimens")):
    d_all = []
    e_all = []
    for k, v in pred.items():
        o, i, c, r = k.split("|")
        if c != "bse_low+se_low" or (i == "-") != (scope == "-"):
            continue
        d = abs(pred["%s|%s|bse_low|%s" % (o, i, r)]["fraction"]
                - pred["%s|%s|se_low|%s" % (o, i, r)]["fraction"])
        d_all.append(100 * d)
        e_all.append(100 * abs(v["fraction"] - v["truth"]))
    ax.plot(d_all, e_all, "o", color=col, ms=5, alpha=0.85, label=lab)
ax.axhline(5, color=ORANGE, lw=1, ls="--")
ax.set_xlabel("|BSE-only − SE-only| estimate (pp)")
ax.set_ylabel("error of the joint estimate (pp)")
ax.legend(frameon=False, fontsize=7.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig4_disagreement.png", dpi=DPI)
plt.close(fig)
print("figures written")
