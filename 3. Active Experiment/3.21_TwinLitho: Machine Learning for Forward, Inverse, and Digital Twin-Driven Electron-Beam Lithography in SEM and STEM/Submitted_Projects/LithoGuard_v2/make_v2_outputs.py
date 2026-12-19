"""Figures for the v2 research summary, built only from results_v2/ outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv

ROOT = Path(__file__).parent
R = ROOT / "results_v2"
FIG = R / "figures"; FIG.mkdir(parents=True, exist_ok=True)
s = json.loads((R / "summary_v2.json").read_text())

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY, GREY2 = "#257de0", "#f47230", "#8c8c8c", "#b5b5b5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GREY2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

FAM_SHORT = {"v1 conditions": "v1 conditions\n(4 fixed shifts)", "In-model random": "In-model\nrandom",
             "High noise": "High noise", "Out-of-model (sub-pixel drift, halo width)": "Out-of-model\n(sub-px drift, halo)",
             "Drifting beam (write 2 steps after first diagnostic)": "Drifting beam"}
fams = list(dict.fromkeys(r["family"] for r in s["methods"]))
look = {(r["family"], r["method"]): r for r in s["methods"]}

METHODS = [("Open-loop physics", "Open-loop physics (organizer baseline)", GREY2, "s"),
           ("Calibrated physics (v1 calib)", "Calibrated physics (v1)", GREY, "D"),
           ("LithoGuard v1 adaptive", "LithoGuard v1 adaptive", ORANGE, "o"),
           ("v2 autonomous (2 diag)", "LithoGuard v2 autonomous", BLUE, "o")]

# 1. Dot + 95% CI per family
fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
y0 = np.arange(len(fams))[::-1]
for k, (key, label, col, mk) in enumerate(METHODS):
    off = (k - 1.5) * 0.17
    for y, fam in zip(y0, fams):
        r = look.get((fam, key))
        if not r: continue
        lo, hi = r["IoU_ci95"]
        ax.plot([lo, hi], [y + off] * 2, color=col, lw=2, solid_capstyle="round")
        ax.plot(r["IoU"], y + off, mk, color=col, ms=6.5, mec="white", mew=1, label=label if y == y0[0] else None)
        if key.startswith("v2"):
            ax.text(hi + 0.012, y + off, f"{r['IoU']:.3f}", va="center", fontsize=7.5, color=INK)
        elif key == "LithoGuard v1 adaptive":
            ax.text(lo - 0.012, y + off, f"{r['IoU']:.3f}", va="center", ha="right", fontsize=7.5, color=INK)
ax.set_yticks(y0, [FAM_SHORT[f] for f in fams])
ax.set_xlim(0, 1.08); ax.set_xlabel("Mean IoU on held-out layouts (95% cluster-bootstrap CI)")
ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(.45, -.2), ncol=2, frameon=False, fontsize=8)
fig.savefig(FIG / "v2_scores.png", dpi=200); plt.close(fig)

# 2. Paired differences vs v1 adaptive
pv = {(r["family"], r["method"]): r for r in s["paired_vs_v1"]}
P = [("v2 calibrated (1 diag)", "v2 calibration only (1 diagnostic)", "#84b9f3", "o"),
     ("control: v2 re-diagnose t=1 (2 diag)", "Control: re-diagnose before write (2 diag)", GREY, "D"),
     ("v2 autonomous (2 diag)", "v2 autonomous policy (2 diag)", BLUE, "o")]
fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
for k, (key, label, col, mk) in enumerate(P):
    off = (k - 1) * 0.22
    for y, fam in zip(y0, fams):
        r = pv.get((fam, key))
        if not r: continue
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [y + off] * 2, color=col, lw=2, solid_capstyle="round")
        ax.plot(r["mean_delta_IoU"], y + off, mk, color=col, ms=6.5, mec="white", mew=1,
                label=label if (y == y0[0] or key.startswith("control")) and label not in ax.get_legend_handles_labels()[1] else None)
        if key == "v2 autonomous (2 diag)":
            ax.text(hi + .008, y + off, f"{r['mean_delta_IoU']:+.3f}  ({r['wins']}W/{r['losses']}L)", va="center", fontsize=7.5)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y0, [FAM_SHORT[f] for f in fams]); ax.set_xscale("symlog", linthresh=0.05, linscale=1.2)
ticks = [-0.02, 0, 0.02, 0.05, 0.1, 0.3]
ax.set_xticks(ticks, [f"{t:+.2f}" if t else "0" for t in ticks]); ax.minorticks_off()
ax.set_xlabel("Paired IoU change vs LithoGuard v1 adaptive (same layouts and observations)")
ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(.45, -.22), ncol=2, frameon=False, fontsize=8)
fig.savefig(FIG / "v2_paired.png", dpi=200); plt.close(fig)

# 3. Predicted vs measured IoU (self-assessment of the twin)
uq = list(csv.DictReader((R / "uq_v2.csv").open()))
fig, ax = plt.subplots(figsize=(3.4, 3.2), layout="constrained")
for pk, ak, col, lab in (("v1_predicted_iou", "v1_actual_iou", ORANGE, "v1: point-estimate twin"),
                         ("v2_predicted_iou", "v2_actual_iou", BLUE, "v2: ensemble expectation")):
    x = np.array([float(u[pk]) for u in uq]); y = np.array([float(u[ak]) for u in uq])
    ax.plot(x, y, "o", ms=4, color=col, alpha=.75, mec="white", mew=.5, label=f"{lab} (MAE {np.mean(abs(x-y)):.3f})")
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
ax.set(xlim=(.2, 1.01), ylim=(.2, 1.01), xlabel="Predicted IoU (no ground truth)", ylabel="Measured IoU (simulated)")
ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.savefig(FIG / "v2_prediction.png", dpi=200); plt.close(fig)

# 4. Drifting-beam example
ex = np.load(R / "examples_v2.npz")
fam = "Drifting beam (write 2 steps after first diagnostic)"
panels = [("target", "Target", "Greys"), ("v1_mask", "v1 adaptive: developed", "Greys"),
          ("auto_mask", "v2 autonomous: developed", "Greys"), ("v2_risk", "v2 uncertainty 4p(1-p)", "Blues")]
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), layout="constrained")
for a, (k, t, cm) in zip(axes, panels):
    arr = ex[f"{fam}|{k}"]
    if k == "v2_risk":
        arr = 4 * arr * (1 - arr)
    a.imshow(arr, origin="lower", cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    a.set_title(t, fontsize=8.5); a.set_xticks([]); a.set_yticks([])
fig.savefig(FIG / "v2_drift_example.png", dpi=200); plt.close(fig)
print("figures written to", FIG)
