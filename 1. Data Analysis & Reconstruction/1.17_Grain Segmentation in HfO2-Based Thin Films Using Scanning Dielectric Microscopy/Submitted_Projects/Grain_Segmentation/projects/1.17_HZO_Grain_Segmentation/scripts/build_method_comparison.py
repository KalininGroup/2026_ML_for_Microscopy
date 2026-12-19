"""Build docs/final_submission/FINAL_METHOD_COMPARISON.csv from the final tables (no new computation)."""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; T = ROOT / "docs/final_submission/tables"
syn = pd.read_csv(T / "synthetic_segmentation_summary.csv"); real = pd.read_csv(T / "real_segmentation_summary.csv").set_index("variant")
mc = pd.read_csv(T / "real_multichannel_summary.csv").set_index("variant"); acc = pd.read_csv(T / "acceptance_check.csv").set_index("method")
rs = pd.read_csv(T / "synthetic_reconstruction_summary.csv"); rr = pd.read_csv(T / "real_reconstruction_summary.csv").set_index("method")
info = {
 "S0": ("classical (frozen v0)", "Otsu foreground + marker watershed", "none", "none", "topography", "reference", 0.3),
 "S1": ("unsupervised", "k-means k=4 on 4 pixel features", "per-image fit", "none", "topography", "recommended (label-free)", 0.3),
 "S2": ("unsupervised", "Gaussian mixture k=4", "per-image fit", "none", "topography", "not recommended (no real gain)", 0.3),
 "S3": ("self-supervised pretrained features", "DINOv2 ViT-S/14 770px + PCA16 + k-means k=6", "PCA/k-means on development data", "none (backbone self-supervised)", "topography", "not recommended", 0.5),
 "S4": ("self-supervised features + classical", "v0 relief + 0.25 x DINOv2 gradient", "w on synthetic development", "none", "topography", "not recommended (no gain)", 0.5),
 "S5": ("pretrained with mask annotations", "SAM 2.1 Hiera-Tiny, v0 centroid prompts", "none (no fine-tuning)", "SA-1B/SA-V masks (pretraining)", "topography", "not recommended (no gain, 42 s/image)", 1.0),
 "S6": ("hybrid", "k-means on lag-corrected F/B average (R2)", "variant chosen on synthetic development", "none", "topography F+B", "recommended (label-free cross-check)", 0.3),
 "S7": ("synthetic-supervised", "U-Net 16/32/64 boundary map + watershed", "250 iterations on generated seeds 5000-5999", "generated synthetic masks only", "topography", "recommended (primary candidate; in-distribution synthetic caveat)", 0.6),
 "v1": ("classical", "v0 + 8-fold test-time augmentation", "none", "none", "topography", "not recommended", 0.3),
 "v2": ("classical", "v0 on R2 fused input", "none", "none", "topography F+B", "not recommended (marginal)", 0.3),
 "v3": ("classical", "v2 + relative size prior f=0.2", "f on synthetic development", "none", "topography F+B", "not recommended (marginal)", 0.3),
}
rows = []
for m, (cat, arch, train, sup, inp, rec, mem) in info.items():
    h = syn[(syn.block == "held_out") & (syn.method == m)]; rb = syn[(syn.block == "robustness") & (syn.method == m)]
    r = real.loc[m] if m in real.index else None
    rows.append(dict(track="segmentation", id=m, category=cat, architecture_or_algorithm=arch, training=train, supervision=sup, input_channels=inp,
        synthetic_heldout_n=int(h.n.iloc[0]) if len(h) else None, synthetic_bf_tol1=h.bf_tol1.iloc[0] if len(h) else None, synthetic_bf_tol2=h.bf_tol2.iloc[0] if len(h) else None,
        synthetic_ari=h.ari.iloc[0] if len(h) else None, synthetic_d_bf_tol2_vs_v0=h.d_bf_tol2_vs_S0.iloc[0] if len(h) else None,
        synthetic_robustness_bf_tol2=rb.bf_tol2.iloc[0] if len(rb) else None,
        real_fb_repeatability=None if r is None else r.fb_repeatability, real_cross_acquisition=None if r is None else r.cross_acquisition,
        real_cross_ci=None if r is None else f"[{r.cross_ci_lo:.3f}, {r.cross_ci_hi:.3f}]", real_regions_per_image=None if r is None else r.regions_per_image,
        real_median_diam_nm=None if r is None else r.median_diam_nm, runtime_s_per_image=h.runtime_s.iloc[0] if len(h) else None, peak_memory_gb_approx=mem,
        acceptance_all_met=bool(acc.loc[m, "all_met"]) if m in acc.index else None, reproducible="yes (frozen config, seeds, hashes)", recommendation=rec))
for v, ch in [("S1_amp", "topography+amplitude"), ("S1_amp_phase", "topography+amplitude+phase"), ("S1_error", "topography+error"), ("S1_amp_phase_error", "topography+amplitude+phase+error"), ("S3_rgb", "topography,amplitude,phase as RGB")]:
    r = mc.loc[v]
    rows.append(dict(track="segmentation-multichannel", id=v, category="unsupervised" if v.startswith("S1") else "self-supervised pretrained features",
        input_channels=ch, real_fb_repeatability=r.fb_repeatability, real_cross_acquisition=r.cross_acquisition, real_cross_ci=f"[{r.cross_ci_lo:.3f}, {r.cross_ci_hi:.3f}]",
        real_regions_per_image=r.regions_per_image, recommendation="not recommended (lower consistency than topography only)", reproducible="yes"))
rinfo = {"R0": ("measured", "none", "none"), "R1": ("training-free", "per-row median", "none"), "R2": ("training-free", "registered lag-corrected F/B average", "none"),
         "R3": ("self-supervised", "structured blind-spot U-Net (5x1 mask)", "single scans, 250 it"), "R4": ("self-supervised", "SPIDER-inspired Noise2Noise U-Net (adaptation)", "F/B pairs, 250-800 it"),
         "R5": ("self-supervised + rule", "R4 with reliability gate z>3", "as R4")}
rrec = {"R0": "reference", "R1": "not recommended (invents ridges, lowers PSNR)", "R2": "recommended segmentation input", "R3": "not recommended (invents ridges, removes structure)",
        "R4": "recommended for labelled denoised visualisation only", "R5": "equivalent to R4 (gate ~1 %)"}
for m, (cat, arch, train) in rinfo.items():
    h = rs[(rs.block == "held_out") & (rs.method == m)].iloc[0]; r = rr.loc[m]
    rows.append(dict(track="reconstruction", id=m, category=cat, architecture_or_algorithm=arch, training=train, supervision="none", input_channels="topography",
        synthetic_psnr_db=h.psnr_db, synthetic_ssim=h.ssim, synthetic_hf_power_ratio=h.spectral_band_power_ratio, synthetic_boundary_recovery_f2=h.boundary_recovery_f_tol2,
        real_heldout_B_from_F_mse_nm2=r.get("n2n_mse_pred_backward_nm2"), real_invented_ridge_fraction=r.invented_ridge_fraction, real_sdm_pfm_corr=r.sdm_pfm_corr_sigma1,
        real_sdm_pfm_v0_consistency=r.v0_boundary_iou_minus_chance, runtime_s_per_image=h.runtime_s, reproducible="yes", recommendation=rrec[m]))
pd.DataFrame(rows).round(4).to_csv(ROOT / "docs/final_submission/FINAL_METHOD_COMPARISON.csv", index=False)
print(len(rows), "rows")
