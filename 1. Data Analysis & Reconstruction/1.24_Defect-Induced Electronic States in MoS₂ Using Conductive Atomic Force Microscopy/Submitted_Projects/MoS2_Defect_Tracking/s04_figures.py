import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
FIG = "figures/"
C1 = "#257de0"
C2 = "#f47230"
C3 = "#00b894"
GREY = "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs(FIG, exist_ok=True)
phys = json.load(open("results/physics.json"))
ivs = {ds: json.load(open("results/iv_%d.json" % ds)) for ds in [1, 2, 3, 4]}

# --- figure 1: drift-corrected contrast maps with defects, and drift tracks ---
z = np.load("work/aligned_1.npz")
bias = z["bias"]
picks = [1.5, 0.5, -0.4, -2.0]
fig = plt.figure(figsize=(16, 4.6))
for j in range(len(picks)):
    k = int(np.flatnonzero(np.isclose(bias, picks[j]))[0])
    ax = fig.add_axes([0.01 + 0.17 * j, 0.08, 0.16, 0.8])
    zz = z["z"][k]
    ax.imshow(zz, cmap="RdBu_r", vmin=-12, vmax=12, extent=[0, 86, 86, 0])
    for de in phys["1"]["defects"]:
        ax.plot(de["x_nm"], de["y_nm"], "o", ms=16, mfc="none", mec="k", mew=1.2)
        ax.text(de["x_nm"] + 3, de["y_nm"] - 3, "#%d" % de["defect"], fontsize=9)
    ax.set_title("%+.1f V%s" % (picks[j], "" if z["measured"][k] else " (position interpolated)"), fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
ax.plot([5, 25], [80, 80], "k-", lw=3)
ax.text(5, 77, "20 nm", fontsize=9)
ax = fig.add_axes([0.73, 0.14, 0.25, 0.72])
cols = {1: C1, 2: C2, 3: C3, 4: GREY}
for ds in [1, 2, 3, 4]:
    a = np.load("work/aligned_%d.npz" % ds)
    sh = -a["shift"] * float(a["size_nm"]) / 256
    sh = sh - sh[0]
    d = np.hypot(sh[:, 0], sh[:, 1])
    m = a["measured"]
    ax.plot(np.arange(len(d)), d, "-", color=cols[ds], lw=1.5, label="D%d (%.0f nm)" % (ds, float(a["size_nm"])))
    ax.plot(np.flatnonzero(m), d[m], "o", color=cols[ds], ms=4)
ax.set_xlabel("frame (2 per bias)")
ax.set_ylabel("drift from first frame (nm)")
ax.legend(frameon=False, fontsize=9)
ax.set_title("Drift (dots: measured from defects)", fontsize=11)
fig.text(0.01, 0.95, "Dataset 1: contrast (z) after drift correction; red = more current, blue = less", fontsize=11)
fig.savefig(FIG + "f1_tracking_drift.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- figure 2: I-V of defects A, B and background, with flagged bias ranges ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, ds in zip(axes, [1, 2]):
    for de, col in zip(ivs[ds]["defects"][:2], [C1, C2]):
        ok = [p for p in de["iv"] if p["ok"]]
        V = np.array([p["v"] for p in ok])
        ax.plot(V, [p["i_def"] for p in ok], "-o", ms=4, color=col, label="defect #%d" % de["defect"])
        bad = np.array([not p["distinguishable"] for p in ok])
        ax.plot(V[bad], np.array([p["i_def"] for p in ok])[bad], "o", ms=7, mfc="white", mec=col)
    ok = [p for p in ivs[ds]["defects"][0]["iv"] if p["ok"]]
    ax.plot([p["v"] for p in ok], [p["i_bg"] for p in ok], "k--", lw=1.5, label="local background")
    ax.set_yscale("symlog", linthresh=30)
    ax.axvspan(-2, phys[str(ds)]["cb_onset_v"], color="#f2f2f2", zorder=0)
    ax.set_xlabel("sample bias (V)")
    ax.set_ylabel("current (pA)")
    ax.set_title("D%d, sweep %s" % (ds, phys[str(ds)]["sweep"]), fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.text(0.5, -0.03, "Open markers: defect not distinguishable from its surroundings (|t| < 3). Grey band: background below conduction onset.",
         ha="center", fontsize=10, color=GREY)
fig.tight_layout()
fig.savefig(FIG + "f2_iv_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- figure 3: the in-gap state and its sweep-direction shift ---
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
pairs = [(1, 2, 0, "86 nm, defect A"), (1, 2, 1, "86 nm, defect B"), (3, 4, 0, "10 nm, single defect")]
for ax, (da, db, idx, title) in zip(axes, pairs):
    for ds, col, lab in [(da, C1, "sweep +2 to -2 V"), (db, C2, "sweep -2 to +2 V")]:
        de = ivs[ds]["defects"][idx]
        ok = [p for p in de["iv"] if p["ok"] and -1.2 <= p["v"] <= 0.4]
        V = np.array([p["v"] for p in ok])
        c = np.array([p["contrast"] for p in ok])
        e = np.array([p["contrast_sem"] for p in ok])
        ax.errorbar(V, c, yerr=2 * e, fmt="-o", ms=5, color=col, capsize=2, label=lab)
        ig = phys[str(ds)]["defects"][idx]["in_gap_state"]
        if ig:
            ax.axvline(ig["v"], color=col, ls=":", lw=1.5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("sample bias (V)")
    ax.set_ylabel("defect - background current (pA)")
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
fig.text(0.5, -0.03, "Inside the gap the current-suppressing defects carry extra current: an occupied in-gap state. "
         "Its peak sits 0.2 V lower when sweeping up (error bars 2 s.e.m., 2 scans x trace/retrace).",
         ha="center", fontsize=10, color=GREY)
fig.tight_layout()
fig.savefig(FIG + "f3_in_gap_state.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("figures written")
