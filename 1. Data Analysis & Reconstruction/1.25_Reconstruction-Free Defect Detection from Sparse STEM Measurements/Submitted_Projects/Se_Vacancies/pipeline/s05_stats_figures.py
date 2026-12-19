import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# --- settings ---
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "work" / "results"
PHY = ROOT / "work" / "physics"
FIG = ROOT / "figures"
DATA = ROOT / "data" / "wse2"
MASKS = ROOT / "work" / "masks"
NBOOT = 2000
SEED = 1
EXAMPLE_IMAGE = 60
EXAMPLE_MASK = "block_k13"
CROP = (300, 300, 300)
MATCH_R = 5.0
C_DIRECT = "#257de0"
C_HARM = "#f47230"
C_SINGLE = "#257de0"
C_DOUBLE = "#00b894"
C_TEXT = "#191919"
C_GRID = "#e5e5e5"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#999999", "axes.labelcolor": C_TEXT,
                     "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False})

FIG.mkdir(parents=True, exist_ok=True)
summary = json.loads((RES / "summary.json").read_text())
per_image = json.loads((RES / "per_image.json").read_text())
masks = json.loads((MASKS / "masks.json").read_text())
frac = {m["name"]: m["fraction"] for m in masks}
rng = np.random.default_rng(SEED)

# --- bootstrap over test frames: 95% CIs and paired differences ---
images = sorted({r["image"] for r in per_image})
boot_idx = rng.integers(0, len(images), size=(NBOOT, len(images)))
table = {}
for r in per_image:
    key = (r["mask"], r["method"])
    if key not in table:
        table[key] = np.zeros((len(images), 3))
    table[key][images.index(r["image"])] = [r["tp"], r["fp"], r["fn"]]
ci = {}
f1_boot = {}
for key in table:
    s = table[key][boot_idx].sum(axis=1)
    p = s[:, 0] / np.maximum(s[:, 0] + s[:, 1], 1)
    rr = s[:, 0] / np.maximum(s[:, 0] + s[:, 2], 1)
    f = 2 * s[:, 0] / np.maximum(2 * s[:, 0] + s[:, 1] + s[:, 2], 1)
    f1_boot[key] = f
    ci[key] = dict(precision=np.percentile(p, [2.5, 97.5]).tolist(),
                   recall=np.percentile(rr, [2.5, 97.5]).tolist(),
                   f1=np.percentile(f, [2.5, 97.5]).tolist())
pairs = []
for m in frac:
    for a, b in [("direct_learned", "harmonic_learned"), ("direct_learned", "direct_rule"),
                 ("harmonic_learned", "harmonic_rule"), ("direct_rule", "harmonic_rule")]:
        d = f1_boot[(m, a)] - f1_boot[(m, b)]
        pairs.append(dict(mask=m, a=a, b=b, mean=float(d.mean()),
                          ci=np.percentile(d, [2.5, 97.5]).tolist(), p_a_better=float((d > 0).mean())))
for row in summary:
    row["ci"] = ci[(row["mask"], row["method"])]
    row["fraction"] = frac[row["mask"]]
(RES / "summary_ci.json").write_text(json.dumps(summary, indent=1))
(RES / "paired.json").write_text(json.dumps(pairs, indent=1))
for p in pairs:
    print("%-10s %-16s - %-16s dF1=%+.3f [%+.3f, %+.3f] P(a>b)=%.3f" % (
        p["mask"], p["a"], p["b"], p["mean"], p["ci"][0], p["ci"][1], p["p_a_better"]))

# --- figure 1: precision / recall / F1 vs measured fraction ---
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
styles = [("direct_learned", C_DIRECT, "-", "o", "Direct, learned"),
          ("harmonic_learned", C_HARM, "-", "s", "Reconstruct, learned"),
          ("direct_rule", C_DIRECT, ":", "o", "Direct, threshold rule"),
          ("harmonic_rule", C_HARM, ":", "s", "Reconstruct, threshold rule")]
for ax, metric in zip(axes, ["precision", "recall", "f1"]):
    for kind, fill in [("block", True), ("rows", False)]:
        for method, color, ls, mk, label in styles:
            pts = [r for r in summary if r["method"] == method and r["mask"].startswith(kind)]
            order = np.argsort([r["fraction"] for r in pts])
            pts = [pts[k] for k in order]
            x = np.array([r["fraction"] * 100 for r in pts])
            y = np.array([r[metric] for r in pts])
            lo = np.array([r["ci"][metric][0] for r in pts])
            hi = np.array([r["ci"][metric][1] for r in pts])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, ls=ls if fill else "--", lw=2,
                        marker=mk, ms=8, mfc=color if fill else "white", mew=1.5, capsize=3,
                        label=(label if kind == "block" else None))
    ax.set_xlabel("measured pixels (%)")
    ax.set_title({"precision": "Precision", "recall": "Recall", "f1": "F1"}[metric], color=C_TEXT)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=C_GRID, lw=0.8)
axes[0].plot([], [], color="#666666", ls="--", marker="o", mfc="white", label="Row-skip scan (open markers)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=10, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
fig.text(0.5, -0.15, "72 held-out frames (36-107); error bars = 95% bootstrap over frames", ha="center", color="#666666", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "f1_metrics_vs_budget.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- figure 2: defect identity from Z-contrast ---
rows = json.loads((PHY / "defect_sites.json").read_text())
frames = json.loads((PHY / "frames.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
bins = np.linspace(-0.4, 1.4, 73)
for cls, color, name in [("blue", C_SINGLE, "blue-labelled"), ("green", C_DOUBLE, "green-labelled")]:
    v = np.array([r["ratio_to_intact_se2"] for r in rows if r["cls"] == cls and r["sublattice"] == "Se2" and r["dist_px"] <= 3])
    ax.hist(v, bins=bins, color=color, alpha=0.85, density=True, label="%s (n=%d), median %.2f" % (name, len(v), np.median(v)),
            edgecolor="white", linewidth=0.5)
for xv, txt in [(1.0, "intact Se$_2$"), (0.5, "one Se missing"), (0.0, "both Se missing")]:
    ax.axvline(xv, color="#666666", ls="--", lw=1)
    ax.text(xv + 0.02, ax.get_ylim()[1] * 0.92, txt, color="#666666", fontsize=9)
ax.set_xlabel("column intensity / intact Se$_2$ column")
ax.set_ylabel("density")
ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.62, 0.55))
ax.set_title("Labelled defects sit on Se$_2$ columns", color=C_TEXT)
ax = axes[1]
ratio = np.array([f["se2_over_w"] for f in frames])
n_eff = np.log(ratio / 2) / np.log(34 / 74)
jitter = rng.uniform(-0.3, 0.3, len(n_eff))
ax.scatter(n_eff, jitter, s=14, color="#666666", alpha=0.7, label="107 frames, median %.2f" % np.median(n_eff))
ax.axvline(1.7, color=C_HARM, ls="--", lw=1.5)
ax.text(1.68, 0.42, "textbook Z$^{1.7}$", color=C_TEXT, ha="right", fontsize=9)
ax.set_xlim(1.0, 2.0)
ax.set_ylim(-0.6, 0.6)
ax.set_yticks([])
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.set_xlabel("effective Z exponent n from intact Se$_2$/W = 2(34/74)$^n$")
ax.set_title("Pixel size %.1f pm from lattice; Se$_2$/W = %.2f" % (np.median([f["pixel_pm"] for f in frames]), np.median(ratio)),
             color=C_TEXT, fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "f2_defect_identity.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- figure 3: example held-out crop, measured pixels and detections ---
image = np.asarray(Image.open(DATA / "image" / ("%d.png" % EXAMPLE_IMAGE)), float) / 255
mask = np.load(MASKS / (EXAMPLE_MASK + ".npy"))
feat = np.load(ROOT / "work" / "features" / ("img%03d.npz" % EXAMPLE_IMAGE))
gt = feat["gt"]
preds = np.load(RES / "test_predictions.npz")
y0, x0, n = CROP
fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
axes[0].imshow(image[y0:y0 + n, x0:x0 + n], cmap="gray")
axes[0].set_title("Full frame (reference, never used)", color=C_TEXT, fontsize=11)
sparse = np.where(mask, image, np.nan)[y0:y0 + n, x0:x0 + n]
axes[1].set_facecolor("black")
axes[1].imshow(sparse, cmap="gray")
axes[1].set_title("Measured: %.0f%% of pixels" % (100 * mask.mean()), color=C_TEXT, fontsize=11)
for ax, method, title in [(axes[2], "direct_learned", "Found from measured pixels only")]:
    p = preds["%s__%s__%d" % (EXAMPLE_MASK, method, EXAMPLE_IMAGE)].astype(float)
    ax.imshow(image[y0:y0 + n, x0:x0 + n], cmap="gray", alpha=0.55)
    d = np.hypot(p[:, None, 0] - gt[None, :, 0], p[:, None, 1] - gt[None, :, 1]) if len(p) else np.zeros((0, len(gt)))
    hit_p = d.min(axis=1) <= MATCH_R if len(p) else np.zeros(0, bool)
    hit_g = d.min(axis=0) <= MATCH_R if len(p) else np.zeros(len(gt), bool)
    inp = (p[:, 0] >= y0) & (p[:, 0] < y0 + n) & (p[:, 1] >= x0) & (p[:, 1] < x0 + n)
    ing = (gt[:, 0] >= y0) & (gt[:, 0] < y0 + n) & (gt[:, 1] >= x0) & (gt[:, 1] < x0 + n)
    ax.scatter(p[inp & hit_p, 1] - x0, p[inp & hit_p, 0] - y0, s=90, facecolors="none", edgecolors="#00b894", lw=2, label="hit")
    ax.scatter(p[inp & ~hit_p, 1] - x0, p[inp & ~hit_p, 0] - y0, s=90, marker="s", facecolors="none", edgecolors="#f47230", lw=2, label="false alarm")
    ax.scatter(gt[ing & ~hit_g, 1] - x0, gt[ing & ~hit_g, 0] - y0, s=90, marker="x", color="#f2a600", lw=2, label="missed")
    ax.set_title(title, color=C_TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].plot([20, 20 + 1000 / 20.52], [n - 20, n - 20], color="white", lw=4)
axes[0].text(20, n - 30, "1 nm", color="white", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / ("f3_example_frame%d.png" % EXAMPLE_IMAGE), dpi=150, bbox_inches="tight")
plt.close(fig)
print("figures saved to", FIG)

# --- figure 4: where it fails (per-class recall, and crops of misses / false alarms) ---
fig = plt.figure(figsize=(12, 4.2))
ax = fig.add_axes([0.05, 0.14, 0.3, 0.76])
for method, color, label in [("direct_learned", C_DIRECT, "direct"), ("harmonic_learned", C_HARM, "reconstruct")]:
    pts = [r for r in summary if r["method"] == method and r["mask"].startswith("block")]
    order = np.argsort([r["fraction"] for r in pts])
    pts = [pts[k] for k in order]
    x = [100 * r["fraction"] for r in pts]
    ax.plot(x, [r["recall_blue"] for r in pts], color=color, lw=2, marker="o", label=label + ": single V$_{Se}$")
    ax.plot(x, [r["recall_green"] for r in pts], color=color, lw=2, ls="--", marker="^", label=label + ": double V$_{Se}$")
ax.set_ylim(0, 1)
ax.set_xlabel("measured pixels (%)")
ax.set_ylabel("recall")
ax.grid(axis="y", color=C_GRID, lw=0.8)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("Recall by defect type", color=C_TEXT, fontsize=11)
# gallery from held-out frames at 20 % block sampling
misses = []
alarms = []
for i in range(36, 108):
    p = preds["%s__direct_learned__%d" % (EXAMPLE_MASK, i)].astype(float)
    g = np.load(ROOT / "work" / "features" / ("img%03d.npz" % i))["gt"]
    if len(p) == 0:
        continue
    d = np.hypot(p[:, None, 0] - g[None, :, 0], p[:, None, 1] - g[None, :, 1])
    for k in np.flatnonzero(d.min(axis=1) > MATCH_R)[:1]:
        alarms.append((i, p[k]))
    for k in np.flatnonzero(d.min(axis=0) > MATCH_R)[:1]:
        misses.append((i, g[k]))
    if len(misses) >= 5 and len(alarms) >= 5:
        break
half = 20
for row, items, title in [(0, misses[:5], "missed (labelled, not found)"), (1, alarms[:5], "false alarm (found, not labelled)")]:
    for k in range(len(items)):
        i, yx = items[k]
        img = np.asarray(Image.open(DATA / "image" / ("%d.png" % i)), float)
        cy = int(np.clip(round(yx[0]), half, 1023 - half))
        cx = int(np.clip(round(yx[1]), half, 1023 - half))
        a = fig.add_axes([0.40 + 0.115 * k, 0.52 - 0.42 * row, 0.105, 0.36])
        a.imshow(img[cy - half:cy + half, cx - half:cx + half], cmap="gray")
        a.plot([yx[1] - cx + half], [yx[0] - cy + half], marker="+", color="#f2a600", ms=14, mew=2)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title("frame %d" % i, fontsize=8, color="#666666")
        if k == 0:
            a.set_ylabel(title.split(" (")[0], fontsize=9, color=C_TEXT)
fig.text(0.40, 0.93, "Direct learned, 20 % sampling: crops (0.8 nm) from full frames", fontsize=10, color=C_TEXT)
fig.savefig(FIG / "f4_failures.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("failure figure saved")
