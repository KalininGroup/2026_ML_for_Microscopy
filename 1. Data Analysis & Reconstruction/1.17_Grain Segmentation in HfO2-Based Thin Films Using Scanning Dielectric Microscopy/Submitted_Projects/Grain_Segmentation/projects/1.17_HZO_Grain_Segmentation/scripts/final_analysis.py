"""Consolidated Phase 6/7 analysis: synthetic tables with paired bootstrap vs S0, reconstruction tables, real-data consistency tables,
acceptance check, grain-size summaries and figures. Reads saved outputs only; trains or tunes nothing.
Writes docs/final_submission/tables/*.csv and docs/final_submission/figures/*.png (figures of real data are dataset-derived)."""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.label_free import metrics as M, realdata as D, segmenters as S  # noqa: E402
from src.evaluation import crossfit as CF  # noqa: E402

P5 = ROOT / "results" / "phase5"
FS = ROOT / "docs" / "final_submission"; T = FS / "tables"; FG = FS / "figures"
rng = np.random.default_rng(20261217)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
INK = "#222222"; GREY = "#9a9a9a"; BLUE = "#2f6db5"; ORANGE = "#d9822b"


def paired_ci(a, b, n=5000):
    d = np.asarray(a) - np.asarray(b); idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1); return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------------- synthetic segmentation ----------------
ev = pd.concat([pd.read_csv(f) for f in glob.glob(str(P5 / "syn_seg/eval/*.csv"))], ignore_index=True)
ev.to_csv(T / "synthetic_segmentation_all_samples.csv", index=False)
keys = ["bf_tol1", "bf_tol2", "bf_tol3", "boundary_iou", "ari", "count_ratio", "median_diam_err_nm", "runtime_s"]
rows = []
for blk, g in ev.groupby("block"):
    base = g[g.method == "S0"].set_index("file")
    for m, h in g.groupby("method"):
        h = h.set_index("file"); common = h.index.intersection(base.index)
        r = dict(block=blk, method=m, n=len(h), **{k: h[k].mean() for k in keys})
        if m != "S0" and len(common):
            r["d_bf_tol2_vs_S0"], r["d_bf_tol2_ci_lo"], r["d_bf_tol2_ci_hi"] = paired_ci(h.loc[common, "bf_tol2"], base.loc[common, "bf_tol2"])
            r["d_ari_vs_S0"], r["d_ari_ci_lo"], r["d_ari_ci_hi"] = paired_ci(h.loc[common, "ari"], base.loc[common, "ari"])
        rows.append(r)
syn = pd.DataFrame(rows); syn.to_csv(T / "synthetic_segmentation_summary.csv", index=False)

# chance reference on held-out: ground truth of another seed shifted by (7, 11) px
from src.synthetic import benchmark as B
ch = []
for s in range(1000, 1040):
    gt = B.generate(s)["labels"]; other = np.roll(B.generate(s + 1)["labels"], (7, 11), axis=(0, 1))
    ch.append(M.segmentation_scores(other, gt))
chance = {k: float(np.mean([c[k] for c in ch])) for k in ch[0]}
json.dump(chance, open(T / "synthetic_chance_reference.json", "w"), indent=1)

# SAM subset comparison (paired, same 10 held-out mid-level images)
sam = ev[(ev.method == "S5")]
if len(sam):
    files = set(sam.file)
    sub = ev[(ev.block == "held_out") & ev.file.isin(files)].groupby("method")[keys].mean()
    sub.to_csv(T / "synthetic_sam_subset_10_heldout_mid.csv")

# ---------------- reconstruction ----------------
rs = pd.concat([pd.read_csv(f) for f in glob.glob(str(P5 / "recon_syn/scores_*.csv"))], ignore_index=True)
rk = ["psnr_db", "ssim", "spectral_band_power_ratio", "gradient_magnitude_correlation", "boundary_recovery_f_tol2", "runtime_s", "gate_fraction"]
rsum = rs.groupby(["block", "method"])[rk].mean().reset_index(); rsum.to_csv(T / "synthetic_reconstruction_summary.csv", index=False)
rsl = rs[rs.block == "held_out"].groupby(["level", "method"])[["psnr_db", "ssim"]].mean().reset_index(); rsl.to_csv(T / "synthetic_reconstruction_by_level.csv", index=False)
rr = pd.read_csv(P5 / "recon_real/scores_real_heldout.csv"); rc = pd.read_csv(P5 / "recon_real/sdm_pfm_consistency_heldout.csv")
rreal = rr.groupby("method").mean(numeric_only=True).join(rc.groupby("method").mean(numeric_only=True), rsuffix="_c") if False else rr.groupby("method").mean(numeric_only=True).join(rc.groupby("method").mean(numeric_only=True).drop(columns=["fold"]), rsuffix="_c")
rreal = rreal[[c for c in ["n2n_mse_pred_backward_nm2", "invented_ridge_fraction", "feature_change_boundary_iou_v0", "band_power_ratio_vs_R0",
                           "gate_fraction", "fb_corr_single_scan", "sdm_pfm_corr_sigma1", "v0_boundary_iou_minus_chance", "runtime_s"] if c in rreal]]
rreal.to_csv(T / "real_reconstruction_summary.csv")
rc.groupby(["fold", "method"]).mean(numeric_only=True).to_csv(T / "real_reconstruction_by_fold.csv")
t6 = P5 / "recon_real/t6_data_sufficiency_fold3.csv"

# ---------------- real segmentation ----------------
rsg = pd.read_csv(P5 / "real_seg/summary_real.csv"); mc = pd.read_csv(P5 / "real_seg/summary_multichannel.csv")
rsg.to_csv(T / "real_segmentation_summary.csv", index=False); mc.to_csv(T / "real_multichannel_summary.csv", index=False)

# ---------------- acceptance check (segmentation track) ----------------
acc = []
real = rsg.set_index("variant")
for m in ["S1", "S2", "S3", "S4", "S6", "S7", "v1", "v2", "v3"]:
    h = syn[(syn.block == "held_out") & (syn.method == m)]; rb = syn[(syn.block == "robustness") & (syn.method == m)]
    if not len(h) or m not in real.index:
        continue
    h, rb = h.iloc[0], (rb.iloc[0] if len(rb) else None); r = real.loc[m]
    c1 = h.d_bf_tol2_vs_S0 >= 0.03 and h.d_bf_tol2_ci_lo > 0 and rb is not None and rb.d_bf_tol2_vs_S0 >= 0.03 and rb.d_bf_tol2_ci_lo > 0
    c2 = r.d_cross_vs_base_lo >= -0.03
    c3 = True if r.fused else (r.fb_repeatability - real.loc["S0", "fb_repeatability"] >= -0.01)
    c4 = (r.cross_acquisition - real.loc["S0", "cross_acquisition"] >= 0.02) or ((not r.fused) and r.fb_repeatability - real.loc["S0", "fb_repeatability"] >= 0.02)
    c5 = h.runtime_s <= 60
    acc.append(dict(method=m, syn_heldout_gain=h.d_bf_tol2_vs_S0, syn_ci=f"[{h.d_bf_tol2_ci_lo:.3f}, {h.d_bf_tol2_ci_hi:.3f}]",
                    syn_robust_gain=None if rb is None else rb.d_bf_tol2_vs_S0, c1_synthetic=c1, c2_cross_lower_bound=c2, c3_fb_not_worse=c3,
                    c4_real_gain_002=c4, c5_runtime=c5, all_met=all([c1, c2, c3, c4, c5])))
pd.DataFrame(acc).to_csv(T / "acceptance_check.csv", index=False)

# ---------------- grain size by material (real, candidate regions) ----------------
sz = []
for v in ["S0", "S1", "S6", "S7"]:
    for m, p in [(m, p) for m in CF.MATERIALS for p in CF.POSITIONS]:
        for mod in ("SDM", "PFM"):
            for d in ("Forward", "Backward", "fused"):
                f = P5 / "real_seg" / v / f"{m}_{p.replace(' ', '')}_{mod}_{d}.npy"
                if f.exists():
                    dd = M.eq_diam_nm(np.load(f))
                    sz.append(dict(variant=v, material=m, position=p, modality=mod, direction=d, n_regions=len(dd), median_eq_diam_nm=np.median(dd),
                                   q25=np.percentile(dd, 25), q75=np.percentile(dd, 75)))
sz = pd.DataFrame(sz); sz.to_csv(T / "real_size_by_image.csv", index=False)
szm = sz.groupby(["variant", "material"]).agg(median_eq_diam_nm=("median_eq_diam_nm", "median"), min_pos=("median_eq_diam_nm", "min"),
                                             max_pos=("median_eq_diam_nm", "max"), regions=("n_regions", "mean")).reset_index()
szm.to_csv(T / "real_size_by_material.csv", index=False)

# ---------------- figures ----------------
# F1 synthetic held-out bars
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
h = syn[syn.block == "held_out"].set_index("method")
order = [m for m in ["S0", "v1", "v2", "v3", "S1", "S2", "S3", "S4", "S6", "S7"] if m in h.index]
for a, k, lab in zip(ax, ["bf_tol1", "ari"], ["Boundary F (1 px)", "Adjusted Rand index"]):
    a.bar(range(len(order)), h.loc[order, k], color=[GREY if m == "S0" else BLUE for m in order], width=0.6)
    a.axhline(chance[k], color=ORANGE, lw=1, ls="--"); a.text(len(order) - 0.5, chance[k], " shifted-truth\n reference", color=ORANGE, fontsize=7, va="bottom", ha="right")
    a.set_xticks(range(len(order))); a.set_xticklabels(order); a.set_title(lab, fontsize=9)
fig.tight_layout(); fig.savefig(FG / "fig1_synthetic_heldout_segmentation.png", dpi=200); plt.close(fig)
# F2 synthetic example
e = json.loads((ROOT / "results/phase4_synthetic/held_out/manifest.json").read_text())["entries"][1]
z = np.load(ROOT / "results/phase4_synthetic/held_out" / e["file"]); mk = {}
for _f in glob.glob(str(P5 / "syn_seg/masks/held_out*.npz")):
    _z = np.load(_f); mk.update({k: _z[k] for k in _z.files})
stem = Path(e["file"]).stem
panels = [("Forward (synthetic)", z["forward"], None), ("Ground truth", z["forward"], z["labels"])]
for m in ["S0", "S1", "S6"]:
    k = f"{stem}__{m}__0"
    if k in mk:
        panels.append((m, z["forward"], mk[k]))
fig, ax = plt.subplots(1, len(panels), figsize=(1.6 * len(panels), 1.9))
from skimage.segmentation import find_boundaries
for a, (t, im, lab) in zip(ax, panels):
    a.imshow(im, cmap="gray"); a.set_title(t, fontsize=8); a.axis("off")
    if lab is not None:
        b = find_boundaries(lab, mode="inner"); ov = np.zeros((*b.shape, 4)); ov[b] = (1, 0.55, 0.1, 1); ov[lab == 0] = (0, 0.3, 0.9, 0.35); a.imshow(ov)
fig.tight_layout(); fig.savefig(FG / "fig2_synthetic_example.png", dpi=200); plt.close(fig)
# F3 reconstruction example
rec = np.load(P5 / "recon_syn/held_out" / e["file"])
pan = [("Reference (clean)", z["reference"]), ("R0 Forward", z["forward"]), ("R2", rec["R2"]), ("R3", rec["R3"]), ("R4", rec["R4"]), ("R5", rec["R5"])]
vmin, vmax = np.percentile(z["reference"], [1, 99])
fig, ax = plt.subplots(1, 6, figsize=(9, 1.8))
for a, (t, im) in zip(ax, pan):
    a.imshow(im[64:192, 64:192], cmap="gray", vmin=vmin, vmax=vmax); a.set_title(t, fontsize=8); a.axis("off")
fig.tight_layout(); fig.savefig(FG / "fig3_synthetic_reconstruction_example.png", dpi=200); plt.close(fig)
# F4 real consistency (dataset-derived)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
d = rsg.copy()
for i, r in d.iterrows():
    ax.errorbar(i, r.cross_acquisition, yerr=[[r.cross_acquisition - r.cross_ci_lo], [r.cross_ci_hi - r.cross_acquisition]], fmt="o", color=GREY if r.variant == "S0" else BLUE, ms=4, capsize=2)
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(range(len(d))); ax.set_xticklabels(d.variant, fontsize=8)
ax.set_ylabel("SDM vs PFM boundary IoU\nminus chance"); ax.set_title("Real data: cross-acquisition consistency (95% position bootstrap)", fontsize=8)
fig.tight_layout(); fig.savefig(FG / "fig4_real_cross_acquisition.png", dpi=200); plt.close(fig)
# F5 sizes by material (dataset-derived)
fig, ax = plt.subplots(figsize=(4.6, 2.8))
for j, v in enumerate(["S0", "S1", "S6", "S7"]):
    s = sz[sz.variant == v]
    for i, m in enumerate(CF.MATERIALS):
        vals = s[s.material == m].median_eq_diam_nm
        ax.scatter(np.full(len(vals), i + (j - 1.5) * 0.18), vals, s=9, color=[GREY, BLUE, ORANGE, "#3a9a5b"][j], label=v if i == 0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels(CF.MATERIALS); ax.set_ylabel("median equivalent diameter (nm)\nper image (candidate regions)")
ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(FG / "fig5_real_size_by_material.png", dpi=200); plt.close(fig)
# F6 real example (dataset-derived)
m, p, mod = "HZO", "Position 2", "SDM"
F = D.load(m, p, mod, "Z", "Forward")
pan = [("SDM topography (Forward)", F, None)] + [(v, F, np.load(P5 / "real_seg" / v / f"{m}_{p.replace(' ', '')}_{mod}_Forward.npy")) for v in ["S0", "S1", "S6", "S7"] if (P5 / "real_seg" / v / f"{m}_{p.replace(' ', '')}_{mod}_Forward.npy").exists()]
fig, ax = plt.subplots(1, len(pan), figsize=(1.9 * len(pan), 2.1))
for a, (t, im, lab) in zip(ax, pan):
    a.imshow(im, cmap="gray", vmin=np.percentile(im, 0.5), vmax=np.percentile(im, 99.5)); a.set_title(t, fontsize=8); a.axis("off")
    if lab is not None:
        b = find_boundaries(lab, mode="inner"); ov = np.zeros((*b.shape, 4)); ov[b] = (1, 0.55, 0.1, 1); a.imshow(ov)
fig.tight_layout(); fig.savefig(FG / "fig6_real_example_HZO_P2_SDM.png", dpi=200); plt.close(fig)
print("analysis done")
