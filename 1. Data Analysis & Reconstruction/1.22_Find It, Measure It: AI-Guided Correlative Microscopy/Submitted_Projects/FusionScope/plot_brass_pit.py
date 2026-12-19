"""Figures B03-B09 for the brass pit chemistry study (reads results written by run_brass_pit.py).

    python plot_brass_pit.py          # ~10 s, no recomputation

Every number drawn here is read from results/brass_pit/pit_chemistry.json or
figure_data.npz, so figures and JSON cannot disagree.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from fsw import io  # noqa: E402
from fsw.plotting import plt, save  # noqa: E402

OUT = Path(__file__).parent / "results" / "brass_pit"
J = json.loads((OUT / "pit_chemistry.json").read_text(encoding="utf-8"))
F = np.load(OUT / "figure_data.npz")
M = np.load(OUT / "frozen_masks.npz")
DPI = 300
d = io.load_brass()
sf, ef = d["sem_frame"], d["eds_frame"]
epx = abs(ef.px)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8})

# window around the pit (SEM pixels)
pr0, pc0 = np.average(np.nonzero(M["pit"]), axis=1)
half = int(6.0 / sf.px)
r0, r1 = max(int(pr0) - half, 0), min(int(pr0) + half, M["pit"].shape[0])
c0, c1 = max(int(pc0) - half, 0), min(int(pc0) + half, M["pit"].shape[1])
x0w, y0w = sf.to_world(c0, r0)
x1w, y1w = sf.to_world(c1, r1)
ext = [x0w, x1w, y1w, y0w]
EX, EY = F["EX"], F["EY"]
inwin = (EX > x0w) & (EX < x1w) & (EY > y0w) & (EY < y1w)


def outline(ax, m, **kw):
    ax.contour(np.linspace(x0w, x1w, c1 - c0), np.linspace(y0w, y1w, r1 - r0), m[r0:r1, c0:c1].astype(float), [0.5], **kw)


def eds_squares(ax, values, mask, cmap, vmin, vmax, alpha=0.85):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    patches, vals = [], []
    for x, y, v in zip(EX[mask], EY[mask], values[mask]):
        patches.append(Rectangle((x - epx / 2, y - epx / 2), epx, epx))
        vals.append(v)
    pc = PatchCollection(patches, cmap=cmap, alpha=alpha, edgecolor="k", linewidth=0.2)
    pc.set_array(np.array(vals)); pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    return pc


# ------------------------------------------------------------------ B03 EDS footprints on AFM + support
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1, 1, 0.8]})
dep = M["depth_nm"]
im = ax[0].imshow(dep[r0:r1, c0:c1], extent=ext, cmap="viridis_r", vmin=-30, vmax=400)
outline(ax[0], M["pit"], colors="w", linewidths=0.8)
outline(ax[0], M["floor"], colors="r", linewidths=0.6)
for x, y in zip(EX[inwin], EY[inwin]):
    ax[0].add_patch(plt.Rectangle((x - epx / 2, y - epx / 2), epx, epx, fill=False, lw=0.15, ec="0.85"))
plt.colorbar(im, ax=ax[0], fraction=0.046, label="depth below local plane (nm)")
ax[0].set_title("AFM depth with the native EDS pixel grid (0.444 µm)\nwhite: pit mask (T = 60 nm), red: core (≥50 % depth)")
pc = eds_squares(ax[1], F["pit_pur"], inwin & (F["pit_pur"] > 0.02), "magma", 0, 1)
outline(ax[1], M["pit"], colors="c", linewidths=0.8)
ax[1].set_xlim(x0w, x1w); ax[1].set_ylim(y1w, y0w); ax[1].set_aspect("equal")
plt.colorbar(pc, ax=ax[1], fraction=0.046, label="footprint purity (fraction of X-ray source inside the pit)")
ax[1].set_title("Pit purity of each EDS pixel (box ⊗ Gaussian σ = 0.15 µm source)")
for a in ax[:2]:
    a.set_xlabel("stage x (µm)"); a.set_ylabel("stage y (µm)")
S = J["native_pixel_support"]
regs = ["pit", "floor", "wall", "rim", "near", "ring_conv"]
lab = ["pit", "core", "flank", "rim\n0–0.5 µm", "0.5–1.5 µm", "ring\n1.5–3 µm"]
n5 = [S[r]["n_eds_px_purity>=0.5"] for r in regs]
n8 = [S[r]["n_eds_px_purity>=0.8"] for r in regs]
xx = np.arange(len(regs))
ax[2].bar(xx - 0.2, n5, 0.4, label="purity ≥ 0.5", color="#4878d0")
ax[2].bar(xx + 0.2, n8, 0.4, label="purity ≥ 0.8", color="#ee854a")
for i, r in enumerate(regs):
    if "resolved_at_EDS_sampling" in S[r] and not S[r]["resolved_at_EDS_sampling"]:
        ax[2].text(i, max(n5[i], n8[i]) + 4, "unresolved", ha="center", color="r", fontsize=7, rotation=90, va="bottom")
ax[2].set_xticks(xx, lab); ax[2].set_ylabel("native EDS pixels"); ax[2].legend(frameon=False)
ax[2].set_title("Native-pixel support per region\n(no interpolated pixels counted)")
fig.tight_layout(); save(fig, OUT / "B03_eds_footprints_on_afm.png", dpi=DPI)

# ------------------------------------------------------------------ B04 composition maps and controls
fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
PM = J["phase_model"]
vmin, vmax = PM["beta_wt"] - 3, PM["alpha_wt"] + 3
pc = eds_squares(ax[0], F["fcu"], inwin, "coolwarm", vmin, vmax, alpha=1)
outline(ax[0], M["pit"], colors="k", linewidths=0.9)
ax[0].set_title("Measured EDS Cu fraction (wt%, native pixels)")
plt.colorbar(pc, ax=ax[0], fraction=0.046, label="Cu wt%")
pc = eds_squares(ax[1], np.where(F["known"], np.nan, F["exp_map"]), inwin & ~F["known"], "coolwarm", vmin, vmax, alpha=1)
eds_squares(ax[1], F["fcu"], inwin & F["known"], "coolwarm", vmin, vmax, alpha=0.25)
outline(ax[1], M["pit"], colors="k", linewidths=0.9)
ax[1].set_title("Expected Cu under pit + 1.5 µm buffer\n(biharmonic inpainting from outside pixels only)")
plt.colorbar(pc, ax=ax[1], fraction=0.046, label="Cu wt%")
cat = np.zeros(EX.shape); cat[F["ring"]] = 1; cat[F["same"]] = 2; cat[F["sel"]] = 3
from matplotlib.colors import ListedColormap  # noqa: E402
pc = eds_squares(ax[2], cat, inwin & (cat > 0), ListedColormap(["#bbbbbb", "#55a868", "#4c72b0", "#c44e52"]), 0, 3, alpha=0.9)
outline(ax[2], M["pit"], colors="k", linewidths=0.9)
ax[2].set_title("Pixel sets: red pit (purity ≥ 0.5), blue same-phase\n(flat, leave-self-out β, matched boundary distance), green ring")
bc = F["bsd_cu"]
ds = 2
im = ax[3].imshow(bc[r0 // ds:r1 // ds, c0 // ds:c1 // ds], extent=ext, cmap="coolwarm", vmin=vmin, vmax=vmax)
outline(ax[3], M["pit"], colors="k", linewidths=0.9)
plt.colorbar(im, ax=ax[3], fraction=0.046, label="BSD-predicted Cu wt% (linear calibration)")
ax[3].set_title("BSD composition at 28 nm, calibrated on flat pixels > 7 µm away\n(inside the pit: topography-confounded, not used)")
for a in ax:
    a.set_xlim(x0w, x1w); a.set_ylim(y1w, y0w); a.set_aspect("equal"); a.set_xlabel("stage x (µm)")
ax[0].set_ylabel("stage y (µm)")
fig.tight_layout(); save(fig, OUT / "B04_composition_maps_and_controls.png", dpi=DPI)

# ------------------------------------------------------------------ B05 spectra and difference with Poisson bands
Ek = F["Ek"]
sp, sc, sr = F["spec_pit"], F["spec_ctl"], F["spec_ring"]
tp, tc, tr = float(F["t_pit"]), float(F["t_ctl"]), float(F["t_ring"])
rp, rc = sp / tp, sc / tc
reb = 3                                                     # 30 eV display bins (statistics use native channels)
nb = len(Ek) // reb
Eb = Ek[:nb * reb].reshape(nb, reb).mean(1)
spb = sp[:nb * reb].reshape(nb, reb).sum(1); scb = sc[:nb * reb].reshape(nb, reb).sum(1)
ratio = (spb / tp) / np.maximum(scb / tc, 1e-12)
rerr = ratio * np.sqrt(1 / np.maximum(spb, 1) + 1 / np.maximum(scb, 1))
fig, ax = plt.subplots(3, 3, figsize=(15, 9), gridspec_kw={"height_ratios": [1.2, 1, 1]})
gs = ax[0, 0].get_gridspec()
for a in ax[0, :]:
    a.remove()
a0 = fig.add_subplot(gs[0, :])
a0.semilogy(Ek, rp, color="#c44e52", lw=0.7, label=f"pit (purity ≥ 0.5, {J['spectra']['roi_fits']['pit (purity>=0.5)']['n_px']} px, {tp:.1f} s live)")
a0.semilogy(Ek, rc, color="#4c72b0", lw=0.7, label=f"same-phase control ({J['spectra']['roi_fits']['same-phase control']['n_px']} px, {tc:.1f} s)")
a0.semilogy(Ek, sr / tr, color="#55a868", lw=0.5, alpha=0.7, label=f"ring 1.5–3 µm ({J['spectra']['roi_fits']['ring 1.5-3 µm']['n_px']} px)")
for nm, e in [("C", .277), ("O", .525), ("Cu L", .93), ("Zn L", 1.012), ("Si", 1.74), ("Fe", 6.40), ("Cu Kα", 8.046), ("Zn Kα", 8.637), ("Cu Kβ", 8.905), ("Zn Kβ", 9.572)]:
    a0.axvline(e, color="0.7", lw=0.4, ls=":"); a0.text(e, 3e3 if e > 2 else 3e4, nm, rotation=90, fontsize=6, va="bottom", ha="right")
a0.set_xlim(0.1, 15); a0.set_ylim(0.05, 1e5); a0.set_ylabel("counts / live s / channel"); a0.legend(frameon=False, fontsize=7)
a0.set_title("Native-pixel ROI spectra (summed counts divided by summed live time)")
a1 = ax[1, 0]; gsr = ax[1, 0].get_gridspec()
for a in ax[1, :]:
    a.remove()
a1 = fig.add_subplot(gsr[1, :])
a1.fill_between(Eb, ratio - 2 * rerr, ratio + 2 * rerr, color="0.8", step="mid", label="±2σ Poisson")
a1.step(Eb, ratio, where="mid", color="k", lw=0.6, label="pit / same-phase control (30 eV bins)")
a1.axhline(1, color="r", lw=0.5)
a1.set_xlim(0.1, 15); a1.set_ylim(0.6, 1.4); a1.set_ylabel("rate ratio"); a1.legend(frameon=True, framealpha=0.95, fontsize=7, loc="upper center", ncol=2)
a1.set_title("Pit / control: soft X-rays and the continuum fall (absorption), Cu Kα rises and Zn Kα falls (composition), O Kα stands out")
for a, (lo, hi, ttl) in zip(ax[2, :], [(0.2, 0.75, "C and O Kα region"), (0.75, 1.3, "Cu L / Zn L"), (7.8, 9.9, "Cu / Zn K lines")]):
    m = (Ek >= lo) & (Ek <= hi)
    scale = (sp[m].sum() / tp) / max(sc[m].sum() / tc, 1e-12) if ttl.startswith("C and") else 1.0
    a.plot(Ek[m], rp[m], color="#c44e52", lw=0.8, label="pit")
    a.plot(Ek[m], rc[m], color="#4c72b0", lw=0.8, label="control")
    if ttl.startswith("C and"):
        a.plot(Ek[m], rc[m] * scale, color="#4c72b0", lw=0.8, ls="--", label=f"control × {scale:.2f} (matched window total)")
    a.fill_between(Ek[m], rp[m] - 2 * np.sqrt(np.maximum(sp[m], 1)) / tp, rp[m] + 2 * np.sqrt(np.maximum(sp[m], 1)) / tp, color="#c44e52", alpha=0.2)
    a.set_title(ttl); a.set_xlabel("energy (keV)"); a.legend(frameon=False, fontsize=6)
ax[2, 0].set_ylabel("counts / live s / channel")
fig.tight_layout(); save(fig, OUT / "B05_pit_vs_control_spectra.png", dpi=DPI)

# ------------------------------------------------------------------ B06 Cu/Zn with CIs and placebo nulls
T = J["placebo_tests"]
fig, ax = plt.subplots(1, 4, figsize=(17, 4))
rp_ = J["real_pit"]
sdp = T["delta_same_phase"]["placebo_sd"]
items = [("pit footprint (measured)", rp_["measured_wt"], 1.96 * sdp),
         ("α phase (GMM, field)", PM["alpha_wt"], 1.96 * PM["within_phase_sd_wt"][1]),
         ("β phase (GMM, field)", PM["beta_wt"], 1.96 * PM["within_phase_sd_wt"][0]),
         ("expected: inpainted from outside", rp_["expected_inpaint_wt"], 1.96 * T["delta_inpaint"]["placebo_sd"]),
         ("same-phase control (β)", rp_["same_phase_wt"], 1.96 * sdp),
         ("ring 1.5–3 µm (mixed)", rp_["ring_wt"], 1.96 * T["delta_ring"]["placebo_sd"])]
for i, (n, v, e) in enumerate(items):
    ax[0].errorbar(v, i, xerr=e, fmt="o", color="#c44e52" if i == 0 else "k", capsize=3)
ax[0].set_yticks(range(len(items)), [i[0] for i in items]); ax[0].invert_yaxis()
ax[0].axvspan(PM["alpha_wt"] - 1.5, PM["alpha_wt"] + 1.5, color="#c44e52", alpha=0.1, label="α ± 1.5 wt% equivalence margin")
ax[0].set_xlabel("Cu wt% (standardless, Cu/(Cu+Zn))"); ax[0].legend(frameon=True, framealpha=0.95, fontsize=6, loc="upper left")
ax[0].set_title("Pit Cu vs references (95 % intervals:\nplacebo scatter for footprints, GMM s.d. for phases)")
for a, key, arr, xl in [(ax[1], "delta_inpaint", F["placebo_dI"], "pit Cu − inpainted expectation (wt%)"),
                        (ax[2], "log_ratio:CuKa/ZnKa", F["placebo_CZ"], "Δ ln(Cu Kα / Zn Kα) vs same-phase control"),
                        (ax[3], "log_ratio:O Ka peak/local continuum", F["placebo_O"], "Δ ln(O Kα peak / local continuum)")]:
    a.hist(arr[np.isfinite(arr)], 40, color="0.7")
    a.axvline(T[key]["real"], color="r", lw=1.5)
    a.set_title(f"real pit z = {T[key]['z']:.1f}, permutation p = {T[key]['p_two_sided_perm']:.3f}\n({T[key]['n_placebos']} shape-matched placebo footprints on flat brass)")
    a.set_xlabel(xl); a.set_ylabel("placebos")
ax[2].axvline(J["model_comparison"]["alpha_minus_beta_log_CuZn_ratio"], color="b", ls="--", lw=1, label="α − β contrast")
ax[2].legend(frameon=False, fontsize=6)
fig.tight_layout(); save(fig, OUT / "B06_cu_zn_and_placebo_nulls.png", dpi=DPI)

# ------------------------------------------------------------------ B07 slope vs X-ray yield (whole field, pit excluded)
fld = F["fld"]
SV = J["slope_vs_xray_yield"]["models"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, key, y, lab_ in [(ax[0], "log(L/K)", F["Lk"], "ln(L band / K lines)"), (ax[1], "log(cont 2-3 / 6.5-7.6 keV)", F["SHc"], "ln(continuum 2–3 / 6.5–7.6 keV)")]:
    az = np.radians(SV[key]["facing_azimuth_deg"])
    proj = -(F["gx_e"] * np.cos(az) + F["gy_e"] * np.sin(az))          # slope facing the inferred detector direction
    xs, ys = proj[fld], y[fld] - np.nanmedian(y[fld])
    q = np.percentile(np.abs(xs), 99)
    bins = np.linspace(-q, q, 9)
    idx = np.digitize(xs, bins)
    mx = [xs[idx == i].mean() for i in range(1, len(bins)) if (idx == i).sum() > 10]
    my = [ys[idx == i].mean() for i in range(1, len(bins)) if (idx == i).sum() > 10]
    se = [ys[idx == i].std() / np.sqrt((idx == i).sum()) for i in range(1, len(bins)) if (idx == i).sum() > 10]
    a.scatter(xs, ys, s=2, color="0.75", rasterized=True)
    a.errorbar(mx, my, yerr=np.array(se) * 2, fmt="o-", color="k", ms=3)
    lim = np.percentile(np.abs(xs), 99.5) * 1.2
    a.set_xlim(-lim, lim); a.set_ylim(np.percentile(ys, 1), np.percentile(ys, 99))
    a.set_xlabel(f"surface slope toward azimuth {SV[key]['facing_azimuth_deg']:.0f}° (dz/ds)")
    a.set_ylabel(lab_ + " (median removed)")
    a.set_title(f"{key}: facing azimuth {SV[key]['facing_azimuth_deg']:.0f}° ± {SV[key]['facing_azimuth_ci95_halfwidth_deg']:.0f}° (95 %)\n"
                f"gradient term significant: {SV[key]['gradient_significant']}  (n = {J['slope_vs_xray_yield']['n_eds_px']} px, block bootstrap)")
ax2 = fig.add_subplot(1, 3, 3, projection="polar"); ax[2].remove()
for key, col in [("log(L/K)", "C0"), ("log(cont 2-3 / 6.5-7.6 keV)", "C1"), ("log(total rate)", "C2")]:
    a_ = np.radians(SV[key]["facing_azimuth_deg"]); hw = np.radians(SV[key]["facing_azimuth_ci95_halfwidth_deg"])
    ax2.plot([a_, a_], [0, 1], color=col, lw=2, label=key)
    ax2.fill_between(np.linspace(a_ - hw, a_ + hw, 30), 0, 1, color=col, alpha=0.15)
mc = J["model_comparison"]["models"]
best = min(mc, key=lambda k: mc[k]["AIC_diag"])
azb = mc[best]["best_azimuth_takeoff_deg_diag"][0]
ax2.plot([np.radians(azb)], [0.9], "r*", ms=12, label=f"pit ray-trace best fit ({azb}°)")
ax2.set_theta_zero_location("E"); ax2.set_theta_direction(-1); ax2.set_yticks([])
ax2.set_title("Inferred EDS detector azimuth (stage x = 0°, +y = 90°)\nINFERRED from data; no geometry in metadata", fontsize=8)
ax2.legend(fontsize=6, loc="lower left", bbox_to_anchor=(-0.3, -0.3), frameon=False)
fig.tight_layout(); save(fig, OUT / "B07_slope_vs_xray_yield.png", dpi=DPI)

# ------------------------------------------------------------------ B08 absorption sensitivity and model comparison
MC = J["model_comparison"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1, 1.4, 1]})
chi = np.array(MC["geometry_chi2_surface_M5"]["chi2"])
im = ax[0].imshow(chi.T, origin="lower", aspect="auto", cmap="magma_r", extent=[-7.5, 352.5, -0.5, len(F["TO"]) - 0.5],
                  vmin=chi.min(), vmax=chi.min() + 60)
ax[0].set_yticks(range(len(F["TO"])), [f"{t}°" for t in F["TO"]])
ax[0].set_xlabel("assumed detector azimuth (°)"); ax[0].set_ylabel("assumed take-off angle")
plt.colorbar(im, ax=ax[0], label="χ² (geometry + Cu/Zn + generation)")
ax[0].set_title("Absorption sensitivity scan (NOT measured geometry):\nray trace through the AFM surface, xraylib μ/ρ, Cu62Zn38")
ok = MC["observables"]
xx = np.arange(len(ok))
obs = np.array([MC["observed_log_ratio_centred"][k] for k in ok]); sd = np.array([MC["placebo_sd"][k] for k in ok])
ax[1].errorbar(xx, obs, yerr=2 * sd, fmt="ks", ms=4, capsize=2, label="observed (±2 placebo s.d.)", zorder=5)
for i, (nm, col) in enumerate([("M2 geometry only: exit-path absorption + generation (H1)", "C0"),
                               ("M3 chemistry only: free Cu/Zn shift + generation (H2)", "C1"),
                               ("M5 free Cu/Zn shift + geometry (H5: H1+H2/H4)", "C2"),
                               ("M7 alpha-phase footprint + geometry + O-bearing surface film (H4+H3)", "C3")]):
    pv = np.array([MC["predictions_diag"][nm][k] for k in ok])
    ax[1].plot(xx + (i - 1.5) * 0.12, pv, "o", color=col, ms=4, label=nm)
ax[1].axhline(0, color="0.6", lw=0.5)
ax[1].set_xticks(xx, ok, fontsize=6.5, rotation=30, ha="right")
ax[1].set_ylabel("Δ ln (pit vs same-phase control)"); ax[1].legend(frameon=False, fontsize=5.5, loc="lower left")
ax[1].set_title("Observables and model predictions")
names = list(MC["models"])
short = [n.split(" ")[0] for n in names]
wd = [MC["models"][n]["akaike_weight_diag"] for n in names]
wf = [MC["models"][n]["akaike_weight_full"] for n in names]
yy = np.arange(len(names))
ax[2].barh(yy - 0.2, wd, 0.4, label="independent placebo noise")
ax[2].barh(yy + 0.2, wf, 0.4, label="full placebo covariance")
ax[2].set_yticks(yy, [f"{s}  ({MC['models'][n]['hypothesis']})  χ²={MC['models'][n]['chi2_diag']:.0f}" for s, n in zip(short, names)], fontsize=7)
ax[2].invert_yaxis(); ax[2].set_xlabel("Akaike weight"); ax[2].legend(frameon=False, fontsize=6)
ax[2].set_title("Model comparison (AIC)")
fig.tight_layout(); save(fig, OUT / "B08_absorption_sensitivity_models.png", dpi=DPI)

# ------------------------------------------------------------------ B09 registration perturbation heatmaps
P_ = J["perturbations"]
st = np.array(P_["translation_grid_um"]) / epx
fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
for a, key, ttl, cm, vr in [(a_, *t_) for a_, t_ in zip(ax, [
        ("heat_delta_inpaint", "pit Cu − inpainted expectation (wt%)", "RdBu_r", (-6, 6)),
        ("heat_frac_alpha_expected", "fraction of pit expected to be α\n(from outside pixels)", "PuOr", (0, 1)),
        ("heat_log_ratio:CuKa/ZnKa", "Δ ln(Cu Kα/Zn Kα) vs same-phase", "RdBu_r", (-0.35, 0.35)),
        ("heat_log_ratio:O Ka peak/local continuum", "Δ ln(O Kα peak/local continuum)", "RdBu_r", (-0.4, 0.4))])]:
    h = np.array(P_[key], float)
    im = a.imshow(h, origin="lower", cmap=cm, vmin=vr[0], vmax=vr[1])
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            a.text(j, i, f"{h[i, j]:.2f}" if abs(h[i, j]) < 10 else f"{h[i, j]:.0f}", ha="center", va="center", fontsize=5.5)
    a.set_xticks(range(len(st)), [f"{s:+.1f}" for s in st]); a.set_yticks(range(len(st)), [f"{s:+.1f}" for s in st])
    a.set_xlabel("Δx (EDS pixels)"); a.set_ylabel("Δy (EDS pixels)"); a.set_title(ttl)
    plt.colorbar(im, ax=a, fraction=0.046)
fig.suptitle("Registration perturbations: every statistic recomputed on native pixels after shifting the EDS grid "
             f"(pixel = {epx:.3f} µm). The Cu/Zn signal switches on/off with the assumed phase under the pit; the O excess stays positive.", fontsize=8)
fig.tight_layout(); save(fig, OUT / "B09_registration_perturbations.png", dpi=DPI)
print("figures written")
