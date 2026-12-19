import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from atoms_challenge.data import read_manifest, read_sample

# --- settings ---
OUT = "figures"
METHODS = ["raw", "gauss1", "gauss2", "nlm", "tv"]
LABELS = {"raw": "raw", "gauss1": "Gauss σ1", "gauss2": "Gauss σ2",
          "nlm": "NL-means", "tv": "TV"}
COLORS = {"raw": "#222222", "gauss1": "#2a78c8", "gauss2": "#7fb2e5",
          "nlm": "#d9822b", "tv": "#3a9e5f"}
EXP_DATA = "data/prepared/experimental"
EXP_IMAGE = 0          # index of experimental image used for the overlay
EXP_METHOD = "gauss2"
TOL = 2.0
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
os.makedirs(OUT, exist_ok=True)

# --- load ---
per = {}
cols = {}
for split in ["test", "experimental"]:
    per[split] = json.load(open("outputs/%s/per_image.json" % split))
    cols[split] = json.load(open("outputs/%s/columns.json" % split))
ana = json.load(open("results/analysis.json"))

# --- figure 1: F1 and error vs noise on synthetic test ---
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
levels = sorted(set(r["noise_level"] for r in per["test"]))
xl = np.arange(len(levels))
for m in METHODS:
    f1 = []
    er = []
    for lv in levels:
        rows = [r for r in per["test"] if r["method"] == m and r["noise_level"] == lv]
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
        ds = sum(r["matched_distance_sum_px"] for r in rows)
        er.append(ds / max(tp, 1))
    ax[0].plot(xl, f1, "-o", ms=3, lw=1.5, color=COLORS[m], label=LABELS[m])
    ax[1].plot(xl, er, "-o", ms=3, lw=1.5, color=COLORS[m])
ax[0].set_xlabel("noise level (ladder index)")
ax[0].set_ylabel("pooled F1 (2 px)")
ax[1].set_xlabel("noise level (ladder index)")
ax[1].set_ylabel("mean matched error (px)")
ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("Synthetic test (21 scenes × 12 noise)", fontsize=9)
ax[1].set_title("Localisation error of matched columns", fontsize=9)
fig.tight_layout()
fig.savefig(OUT + "/f1_noise_ladder.png", dpi=200)
plt.close(fig)

# --- figure 2: enhancement audit + experimental overlay ---
fig = plt.figure(figsize=(7.2, 3.0))
axa = fig.add_axes([0.07, 0.17, 0.40, 0.70])
enh = METHODS[1:]
w = 0.2
xs = np.arange(len(enh))
bars = [("test", "new", "added, synthetic", "#2a78c8"),
        ("test", "lost", "removed, synthetic", "#9cc3ea"),
        ("experimental", "lost", "removed, experimental", "#c8452a")]
for j in range(len(bars)):
    sp, kind, lab, colr = bars[j]
    vals = []
    for m in enh:
        v = ana[sp][m][kind + "_columns_real"]
        vals.append(np.nan if v is None else v)
    axa.bar(xs + (j - 1) * w, vals, w * 0.9, color=colr, label=lab)
axa.set_xticks(xs)
axa.set_xticklabels([LABELS[m] for m in enh])
axa.set_ylabel("fraction that are real columns")
axa.set_ylim(0, 1.05)
axa.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.22), ncol=2)
rows = read_manifest(EXP_DATA, None)
img, ref = read_sample(EXP_DATA, rows[EXP_IMAGE])
iid = rows[EXP_IMAGE]["image_id"]
pts = {}
for m in ["raw", EXP_METHOD]:
    pts[m] = []
with open("outputs/experimental/predictions.csv") as fh:
    for r in csv.DictReader(fh):
        if r["image_id"] == iid and r["method"] in pts:
            pts[r["method"]].append([float(r["x"]), float(r["y"])])
raw = np.array(pts["raw"])
enp = np.array(pts[EXP_METHOD])
d_lost, _ = cKDTree(enp).query(raw)
d_ref, _ = cKDTree(ref).query(raw)
lost = d_lost > TOL
axo = fig.add_axes([0.55, 0.05, 0.42, 0.88])
axo.imshow(img, cmap="gray")
axo.scatter(enp[:, 0], enp[:, 1], s=14, facecolors="none", edgecolors="#4fb0ff",
            lw=0.8, label="kept after " + LABELS[EXP_METHOD])
real_lost = lost & (d_ref <= TOL)
fake_lost = lost & (d_ref > TOL)
axo.scatter(raw[real_lost, 0], raw[real_lost, 1], s=30, marker="x", color="#ff5a36",
            lw=1.2, label="real column removed")
axo.scatter(raw[fake_lost, 0], raw[fake_lost, 1], s=30, marker="+", color="#ffd34f",
            lw=1.2, label="false column removed")
axo.set_axis_off()
axo.legend(frameon=True, fontsize=6.5, loc="lower right")
axo.set_title("Experimental image %d: raw vs %s" % (EXP_IMAGE, LABELS[EXP_METHOD]),
              fontsize=8)
fig.savefig(OUT + "/f2_enhancement_audit.png", dpi=200)
plt.close(fig)
print("overlay lost", int(lost.sum()), "real", int(real_lost.sum()))

# --- figure 3: confidence ranking (column precision vs coverage) ---
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
cov = np.linspace(0.05, 1.0, 40)
panels = [("test", "raw"), ("test", "gauss1")]
for k in range(2):
    sp, m = panels[k]
    cm = [c for c in cols[sp] if c["method"] == m]
    tp = np.concatenate([np.array(c["is_tp"], bool) for c in cm])
    st = np.concatenate([np.array(c["stability"], float) for c in cm])
    sc = np.concatenate([np.array(c["starter_conf"], float) for c in cm])
    rng = np.random.default_rng(0)
    tie = rng.random(len(tp)) * 1e-6     # random tie-break so ties are not ordered
    curves = [("noise-stress stability", st + tie, "#2a78c8"),
              ("starter confidence", sc + tie, "#888888")]
    for name, s, colr in curves:
        order = np.argsort(-s)
        prec = []
        for c in cov:
            n = max(int(round(c * len(order))), 1)
            prec.append(tp[order[:n]].mean())
        ax[k].plot(cov, prec, lw=1.6, color=colr, label=name)
    ax[k].axhline(tp.mean(), color="#bbbbbb", lw=0.8, ls="--")
    auc_s = ana[sp][m]["auroc"]["stability"]
    auc_c = ana[sp][m]["auroc"]["starter"]
    ax[k].set_title("%s, %s: AUROC %.2f vs %.2f" % ("synthetic test", LABELS[m],
                    auc_s, auc_c), fontsize=8.5)
    ax[k].set_xlabel("fraction of columns accepted")
    ax[k].set_ylabel("precision of accepted columns")
ax[0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(OUT + "/f3_confidence.png", dpi=200)
plt.close(fig)
print("saved figures")

# --- figure 4: failure case, original vs enhanced with references and stability ---
FAIL_IMAGE = 7
row = rows[FAIL_IMAGE]
img, ref = read_sample(EXP_DATA, row)
iid = row["image_id"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.7))
panel_methods = ["raw", "gauss1"]
for k in range(2):
    m = panel_methods[k]
    cm = [c for c in cols["experimental"] if c["method"] == m and c["image_id"] == iid][0]
    p = []
    with open("outputs/experimental/predictions.csv") as fh:
        for r in csv.DictReader(fh):
            if r["image_id"] == iid and r["method"] == m:
                p.append([float(r["x"]), float(r["y"])])
    p = np.array(p)
    st = np.array(cm["stability"], float)
    tp = np.array(cm["is_tp"], bool)
    show = img
    if m == "gauss1":
        from scipy.ndimage import gaussian_filter
        show = gaussian_filter(img.astype(float), 1.0)
    ax[k].imshow(show, cmap="gray")
    d_ref, _ = cKDTree(p).query(ref)
    miss = d_ref > TOL
    ax[k].scatter(ref[:, 0], ref[:, 1], s=40, facecolors="none", edgecolors="#7fdcff",
                  lw=0.6, label="reference")
    sc = ax[k].scatter(p[:, 0], p[:, 1], c=st, cmap="viridis", vmin=0.5, vmax=1, s=12,
                       label="prediction (colour = stability)")
    ax[k].scatter(p[~tp, 0], p[~tp, 1], s=60, marker="s", facecolors="none",
                  edgecolors="#ff5a36", lw=1.0, label="false positive")
    ax[k].scatter(ref[miss, 0], ref[miss, 1], s=60, marker="D", facecolors="none",
                  edgecolors="#ffd34f", lw=1.0, label="missed column")
    pr = [r for r in per["experimental"] if r["image_id"] == iid and r["method"] == m][0]
    ax[k].set_title("%s: F1 %.3f, image confidence %.3f" % (LABELS[m], pr["f1"],
                    pr["image_confidence"]), fontsize=8.5)
    ax[k].set_axis_off()
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=4,
           bbox_to_anchor=(0.45, -0.04))
cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("column stability under added noise")
fig.savefig(OUT + "/f4_failure_case.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("saved f4")
