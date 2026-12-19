"""Brass: complete end-to-end demonstration (Tasks 1-3).

python run_brass.py            -> results/brass/*.png, results/brass/summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from fsw import afm, bsd, eds, features, io, planner, registration as R, workflow  # noqa: E402
from fsw.plotting import dump_json, plt, save, scalebar, show  # noqa: E402

OUT = Path(__file__).parent / "results" / "brass"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
SUMMARY: dict = {}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# =========================================================== 0. load
d = io.load_brass()
sf, af, ef = d["sem_frame"], d["afm_frame"], d["eds_frame"]
SH = sf.shape
dec = bsd.decompose(d["bsd"])
S = dec["S"]
vb = dec["valid"]
log("loaded; SEM px", sf.px, "AFM px", af.px, "EDS px", ef.px)

# =========================================================== 1. registration
scale = (sf.px / af.px, sf.py / af.py)
reg = {}
for k in ("trace", "retrace"):
    reg[k] = R.register(R.highpass(S, 6), vb, R.highpass(d[f"afm_{k}"], 3.5), scale,
                        moving_px_um=(af.px, af.py))
cp = reg["trace"].control_points


# alternative transforms evaluated on the same independent control points
def nominal_fn(c, r):
    x, y = sf.to_world(c, r)
    return af.to_pix(x, y)


pr = d["provided_registration"]["afm_to_sem"]
ratio = (pr["native_pixel_scale_ratio_sem_per_afm_x"], pr["native_pixel_scale_ratio_sem_per_afm_y"])
t_prov = pr["anchor_translation_sem_grid_pixels"]


def provided_fn(c, r):
    return (np.asarray(c) - t_prov[0]) / ratio[0], (np.asarray(r) - t_prov[1]) / ratio[1]


reg_table = {
    "stage_coordinates_nominal": R.eval_transform_on_cp(cp, nominal_fn, (af.px, af.py)),
    "provided_single_anchor_transform": R.eval_transform_on_cp(cp, provided_fn, (af.px, af.py)),
}
for kname, v in reg["trace"].loo.items():
    reg_table[f"ours_{kname}_independent_holdout"] = v
# independent landmarks: extrema found separately in BSD and AFM (not used by the fit)
feat_chk = R.feature_landmark_check(R.highpass(np.where(vb, d["bsd_height_saved"], np.nanmedian(d["bsd_height_saved"])), 6),
                                    vb & ~ndi.binary_dilation(~vb, iterations=20),
                                    R.highpass(d["afm_trace"], 3.5), reg["trace"].model, (af.px, af.py), sigma_fixed=2.0)
reg_table["ours_quadratic_feature_landmarks"] = {k: feat_chk[k] for k in ("median_um", "p90_um", "n")}
# trace vs retrace model agreement across the field
rr, cc = np.mgrid[0:SH[0]:50, 0:SH[1]:50]
a1 = np.array(reg["trace"].model(cc.ravel(), rr.ravel()))
a2 = np.array(reg["retrace"].model(cc.ravel(), rr.ravel()))
inside = np.isfinite(R.warp_to_fixed(d["afm_trace"], reg["trace"].model, SH))[rr.ravel(), cc.ravel()]
dtr = np.hypot((a1[0] - a2[0]) * af.px, (a1[1] - a2[1]) * af.py)[inside]
reg_table["trace_vs_retrace_model_difference"] = {"median_um": float(np.median(dtr)), "p90_um": float(np.percentile(dtr, 90))}
SUMMARY["registration_afm_to_sem"] = {
    "table_um": reg_table, "n_control_points": int(len(cp)), "notes": reg["trace"].notes,
    "internal_loo_residual_um (overlapping tiles; consistency, not accuracy)": reg["trace"].loo_internal,
    "validation_levels": "independent_holdout: held-out tile plus every tile sharing pixels with it removed from the fit; "
                         "feature_landmarks: extrema detected separately in the BSD-derived (instrument SfS) height and the AFM height, matched after the transform; an upper bound because it includes the localisation error of both maps",
    "feature_landmarks_detail": {k: v for k, v in feat_chk.items() if k not in ("fixed_xy", "err_um")}}
log("AFM registration", {k: round(v["median_um"], 3) for k, v in reg_table.items()})

H = R.warp_to_fixed(d["afm_trace"], reg["trace"].model, SH)          # µm on SEM grid
Hret = R.warp_to_fixed(d["afm_retrace"], reg["retrace"].model, SH)
in_afm = np.isfinite(H)
H_prov = d["afm_trace_provided_on_sem"]

# drift field figure
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
show(ax[0], R.highpass(S, 6), "BSD sum (high-pass) + control points")
ax[0].scatter(cp[:, 0], cp[:, 1], s=12, c=cp[:, 4], cmap="viridis")
mtr = R.PolyMap("translation", np.array([np.median(cp[:, 2] - cp[:, 0] * scale[0])]),
                np.array([np.median(cp[:, 3] - cp[:, 1] * scale[1])]), base_scale=scale)
pc, prr = mtr(cp[:, 0], cp[:, 1])
q = ax[1].quiver(cp[:, 0], cp[:, 1], (cp[:, 2] - pc) * af.px, -(cp[:, 3] - prr) * af.py, angles="xy",
                 scale_units="xy", scale=0.002, color="C3")
ax[1].set_xlim(0, SH[1]); ax[1].set_ylim(SH[0], 0); ax[1].set_aspect("equal")
ax[1].set_title("Residual of best rigid shift at control points\n(AFM slow-scan drift; arrows x500)", fontsize=9)
names = list(reg_table.keys())
vals = [reg_table[n]["median_um"] for n in names]
p90 = [reg_table[n]["p90_um"] for n in names]
ax[2].barh(range(len(names)), vals, color="C0", label="median")
ax[2].barh(range(len(names)), p90, color="C0", alpha=0.3, label="90th pct")
ax[2].set_yticks(range(len(names)))
ax[2].set_yticklabels([n.replace("_", " ") for n in names], fontsize=8)
ax[2].set_xscale("log"); ax[2].set_xlabel("landmark error (µm)"); ax[2].legend(fontsize=8)
ax[2].axvline(af.px, color="k", ls=":", lw=1); ax[2].text(af.px, -0.7, "1 AFM px", fontsize=7)
save(fig, OUT / "01_registration_afm.png")

# ------------------------------------------------ EDS -> SEM (translation)
cube = np.asarray(d["eds_cube"], float)
E = d["eds_energy"]
tot = cube.sum(-1)
Sb = ndi.gaussian_filter(np.where(vb, S, np.nanmedian(S)), ef.px / sf.px / 2.0)
er, ec = np.mgrid[0:ef.shape[0], 0:ef.shape[1]]
ex, ey = ef.to_world(ec, er)


def sem_on_eds(dx, dy):
    c, r = sf.to_pix(ex + dx, ey + dy)
    ok = (c >= 0) & (c <= SH[1] - 1) & (r >= 0) & (r <= SH[0] - 1)
    v = ndi.map_coordinates(Sb, [r, c], order=1)
    return v, ok


best = None
grid = np.arange(-8, 8.01, 0.1)
nccmap = np.zeros((len(grid), len(grid)))
for i, dy in enumerate(grid):
    for j, dx in enumerate(grid):
        v, ok = sem_on_eds(dx, dy)
        if ok.sum() < 0.3 * ok.size:
            continue
        nccmap[i, j] = np.corrcoef(v[ok], tot[ok])[0, 1]
i, j = np.unravel_index(np.argmax(nccmap), nccmap.shape)
eds_shift = (grid[j], grid[i])
# uncertainty: region where NCC within 2% of peak
near = nccmap > nccmap[i, j] - 0.02 * abs(nccmap[i, j])
yy, xx = np.nonzero(near)
eds_shift_unc = (float(np.ptp(grid[xx]) / 2 + 0.05), float(np.ptp(grid[yy]) / 2 + 0.05))
SUMMARY["registration_eds_to_sem"] = {
    "model": "translation (scale fixed by scan metadata 40 µm / 90 px)",
    "shift_um_xy": [float(eds_shift[0]), float(eds_shift[1])],
    "half_width_of_ncc_peak_um": eds_shift_unc, "peak_ncc": float(nccmap[i, j]),
    "anchor": "dominated by the inclusion/pit (only feature visible in both SEM and EDS total counts)",
    "provided_eds_on_sem_grid_offset_um": None,
}
log("EDS shift", eds_shift, "ncc", nccmap[i, j], "unc", eds_shift_unc)


def eds_to_sem_grid(img, order=1):
    """Resample an EDS-grid image onto the SEM grid using the fitted shift."""
    rr_, cc_ = np.mgrid[0:SH[0], 0:SH[1]]
    x, y = sf.to_world(cc_, rr_)
    c, r = ef.to_pix(x - eds_shift[0], y - eds_shift[1])
    return ndi.map_coordinates(np.asarray(img, float), [r, c], order=order, mode="nearest")


# =========================================================== 2. EDS chemistry
cum = cube.sum((0, 1))
cal = eds.calibrate_k_templates(E, cum)
fit = eds.fit_lines_cube(cube, E, cal)
fcu, fcu_sd, sens = eds.cu_fraction(fit["Cu Ka"], fit["Zn Ka"], fit["Cu Ka_sd"], fit["Zn Ka_sd"])
mu, sdv, pi, post = eds.gmm_1d(fcu.ravel())
p_alpha = post(fcu)[..., 1]  # higher-Cu component = alpha
fcu3 = ndi.uniform_filter(fcu, 3)
mu3, sd3, pi3, post3 = eds.gmm_1d(fcu3.ravel())
p_alpha3 = post3(fcu3)[..., 1]
phase = np.where(p_alpha3 > 0.9, 1, np.where(p_alpha3 < 0.1, 0, -1))  # 1 alpha, 0 beta, -1 unresolved
thr_cu = float(0.5 * (mu3[0] + mu3[1]))
# point spectrum
pt, Ep = d["eds_point_counts"], d["eds_point_energy"]
calp = eds.calibrate_k_templates(Ep, pt)
mpt, Dp = eds.design_matrix(Ep, calp)
coef = np.linalg.lstsq(Dp, pt[mpt], rcond=None)[0]
fpt, fpt_sd, _ = eds.cu_fraction(coef[0], coef[2], np.sqrt(abs(coef[0]) + 1), np.sqrt(abs(coef[2]) + 1))
pcol, prow = ef.to_pix(d["eds_point_xy"][0] - eds_shift[0] * 0, d["eds_point_xy"][1] - eds_shift[1] * 0)
# the point spectrum and the map come from the same EDS scan system -> compare in EDS coords
inmap = 0 <= pcol < ef.shape[1] and 0 <= prow < ef.shape[0]
map_at_point = float(fcu3[int(round(prow)), int(round(pcol))]) if inmap else None
# inclusion ROI spectrum vs matrix
incl_eds = ndi.gaussian_filter(tot, 0.7) < np.percentile(ndi.gaussian_filter(tot, 0.7), 1.5)
lab, n = ndi.label(incl_eds)
sizes = ndi.sum(incl_eds, lab, range(1, n + 1))
incl_eds = lab == (np.argmax(sizes) + 1)
ring = ndi.binary_dilation(incl_eds, iterations=4) & ~ndi.binary_dilation(incl_eds, iterations=1)
spec_in = cube[incl_eds].sum(0)
spec_ring = cube[ring].sum(0)
screen, kscale = eds.screen_elements(spec_in, spec_ring, E)
fin_in = fcu3[incl_eds].mean()
fin_ring = fcu3[ring].mean()
SUMMARY["eds"] = {
    "template_calibration": cal,
    "sensitivity": sens,
    "mean_Cu_wt_frac": float(fcu.mean()),
    "per_pixel_sd": float(np.median(fcu_sd)),
    "gmm_3x3": {"means": mu3.tolist(), "sds": sd3.tolist(), "area_fractions": pi3.tolist()},
    "phase_assignment": {"alpha_Cu_rich_mean_wt": float(mu3[1]), "beta_mean_wt": float(mu3[0]),
                         "threshold": thr_cu,
                         "fraction_alpha": float((phase == 1).mean()), "fraction_beta": float((phase == 0).mean()),
                         "fraction_unresolved": float((phase == -1).mean())},
    "point_spectrum": {"Cu_wt_frac": float(fpt), "sd": float(fpt_sd), "map_value_at_point": map_at_point,
                       "point_xy_um": list(d["eds_point_xy"]), "inside_map": bool(inmap),
                       "phase": "beta" if fpt < thr_cu else "alpha"},
    "inclusion_roi": {"n_pixels": int(incl_eds.sum()),
                      "total_counts_ratio_in_vs_ring": float(tot[incl_eds].mean() / tot[ring].mean()),
                      "Cu_frac_in": float(fin_in), "Cu_frac_ring": float(fin_ring),
                      "continuum_scale_in_over_ring": kscale,
                      "line_screen_top": [{"line": s[0], "excess_counts": round(s[1], 1), "z": round(s[2], 1),
                                           "overlaps_major_line": s[5]} for s in screen[:10]],
                      "CuL_over_CuK_in_vs_ring": float(
                          (eds.window_net(spec_in, E, "Cu La")[0] / eds.window_net(spec_in, E, "Cu Ka")[0]) /
                          (eds.window_net(spec_ring, E, "Cu La")[0] / eds.window_net(spec_ring, E, "Cu Ka")[0])),
                      "interpretation": "SCREEN ONLY (summed spectra over unequal pixel counts; the continuum scale is not a per-pixel "
                                        "ratio). Superseded by run_brass_pit.py: soft lines and continuum are lost to exit-path "
                                        "absorption, the footprint is Cu-rich by the alpha-beta contrast (alpha grain vs Zn "
                                        "depletion undecided) and carries a thin O-bearing film."},
}
log("EDS alpha/beta", mu3, pi3, "point", fpt, "map@point", map_at_point)

fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
show(ax[0, 0], tot, "EDS total counts / pixel (0.5 s)", cbar=True)
show(ax[0, 1], fcu * 100, "Cu wt% (K-line fit, standardless)", cmap="viridis", cbar=True, label="wt% Cu")
show(ax[0, 2], fcu_sd * 100, "1-sigma Poisson uncertainty (wt%)", cmap="magma", cbar=True)
cm = plt.get_cmap("coolwarm")
ph_rgb = np.zeros(phase.shape + (3,))
ph_rgb[phase == 1] = (0.85, 0.45, 0.1)
ph_rgb[phase == 0] = (0.2, 0.45, 0.8)
ph_rgb[phase == -1] = (0.8, 0.8, 0.8)
ax[1, 0].imshow(ph_rgb)
ax[1, 0].contour(incl_eds, [0.5], colors="k", linewidths=1)
if inmap:
    ax[1, 0].plot(pcol, prow, "w*", ms=14, mec="k")
ax[1, 0].set_title("Phase: orange = alpha (Cu-rich), blue = beta,\ngrey = unresolved (P<0.9); star = point spectrum", fontsize=9)
ax[1, 0].set_xticks([]); ax[1, 0].set_yticks([])
h = np.histogram(fcu3.ravel() * 100, 120)
ax[1, 1].hist(fcu.ravel() * 100, 120, alpha=0.4, label="per pixel")
ax[1, 1].hist(fcu3.ravel() * 100, 120, alpha=0.6, label="3x3 mean")
for m_, s_ in zip(mu3, sd3):
    ax[1, 1].axvline(m_ * 100, color="k", ls="--")
ax[1, 1].axvline(fpt * 100, color="r", label=f"point spectrum {fpt*100:.1f}%")
ax[1, 1].set_xlabel("Cu wt%"); ax[1, 1].legend(fontsize=8)
ax[1, 1].set_title(f"alpha {mu3[1]*100:.1f}% / beta {mu3[0]*100:.1f}% Cu (area {pi3[1]*100:.0f}/{pi3[0]*100:.0f}%)", fontsize=9)
Ek = E / 1000
ax[1, 2].semilogy(Ek, spec_ring * kscale + 1, label="ring around inclusion (scaled)")
ax[1, 2].semilogy(Ek, spec_in + 1, label="inclusion")
ax[1, 2].set_xlim(0.1, 10.5)
for s in [s for s in screen if not s[5]][:3]:
    ax[1, 2].axvline(eds.LINES[s[0]], color="r", lw=0.6)
    ax[1, 2].text(eds.LINES[s[0]], ax[1, 2].get_ylim()[1] * 0.3, f"{s[0]} z={s[2]:.0f}", rotation=90, fontsize=7)
ax[1, 2].legend(fontsize=7); ax[1, 2].set_xlabel("keV")
ax[1, 2].set_title("Inclusion ROI spectrum vs surrounding matrix", fontsize=9)
save(fig, OUT / "02_eds_phases.png")

np.savez_compressed(OUT / "cache_core.npz", H=H, Hret=Hret, fcu=fcu, fcu3=fcu3, p_alpha3=p_alpha3, phase=phase,
                    eds_shift=np.array(eds_shift))
SUMMARY["_elapsed_s_stage1"] = time.time() - T0
dump_json(SUMMARY, OUT / "summary_stage1.json")
log("stage 1 done")

# point-spectrum location consistency: distance to the nearest map pixel of the same phase
if inmap:
    same = (phase == (1 if fpt >= thr_cu else 0))
    dist = ndi.distance_transform_edt(~same) * ef.px
    SUMMARY["eds"]["point_spectrum"]["distance_to_nearest_same_phase_um"] = float(dist[int(round(prow)), int(round(pcol))])
    SUMMARY["eds"]["point_spectrum"]["note"] = ("point spectrum composition disagrees with the map at its saved position; "
                                                "its saved coordinates are uncertain by at least this distance")

# =========================================================== 3. Task 2: BSD geometry vs AFM
log("Task 2: BSD surface reconstruction benchmark")
p = sf.px
SIG = 2.0  # smoothing (SEM px) ~ 1 AFM pixel; documented choice
region = ndi.binary_erosion(in_afm & vb, iterations=10)
# inclusion on the SEM grid from the BSD sum itself (more precise than the EDS footprint)
lab_i, props_i = features.blobs(S, -1, sigma=3, z_thresh=5, min_area=2000, mask=vb)
incl_sem = np.zeros(SH, bool)
if props_i:
    big = max(props_i, key=lambda q: q.area)
    incl_sem = lab_i == big.label
incl_zone = ndi.binary_dilation(incl_sem, iterations=25)
extra_h = {}
try:  # sem2surface (external package; output reoriented: flipud(Z).T)
    import tifffile
    import sem2surface as s2s
    tmp = OUT / "cache_s2s"
    tmp.mkdir(exist_ok=True)
    paths = []
    for qn in ("NE", "NW", "SW", "SE"):
        a_ = d["bsd"][qn]
        tifffile.imwrite(tmp / f"{qn}.tif", np.where(np.isfinite(a_), a_, np.nanmedian(a_)).astype(np.float32))
        paths.append(tmp / f"{qn}.tif")
    _, _, _, Zs2s, _ = s2s.construct_surface(paths, pixelsize=p * 1e-6, orientation="consistent", output_dir=tmp)
    extra_h["sem2surface_external"] = np.flipud(Zs2s).T
except Exception as e:  # pragma: no cover
    log("sem2surface unavailable:", e)
gb = workflow.geometry_benchmark(d["bsd"], H, p, region, saved_height=d["bsd_height_saved"], extra_heights=extra_h,
                                 sig=SIG, exclude=incl_zone)
table2, heights = gb["table"], gb["heights"]
tr, te = gb["split0"]
gxr, gyr = gb["ref_slopes"]
gxp, gyp = gb["pca_slopes"]
best_slopes = gb["cal_slopes"]
pca_info = gb["info"]["pca_orientation"]
SUMMARY["detector_response_from_afm_calibration"] = gb["info"]["detector_response"]
feats = [ndi.gaussian_filter(np.nan_to_num(dec[k]), SIG) for k in "ABR"]  # survey features reused in Task 1
Hs = ndi.gaussian_filter(np.nan_to_num(H), SIG)  # smoothed AFM height, reused in Task 1
dump_json(gb["info"]["full_field_slope_model"], OUT / "bsd_slope_model.json")  # reused for the cross-sample test
# AFM noise floor: retrace vs trace through the same evaluation
nf = bsd.height_metrics(np.nan_to_num(Hret), H, tr, te, 2, True)
table2["AFM_retrace_vs_trace_(noise_floor)"] = {"height_r": nf["pearson_r"], "height_rmse_nm": nf["rmse_um"] * 1000,
                                               "fitted_scale": nf["scale"],
                                               "reference_free_r": bsd.reference_free_r(Hret, H, region, te)}
SUMMARY["task2_geometry_table"] = table2
SUMMARY["task2_reference"] = {"afm_rms_height_nm_test": table2["afm_calibrated_ABR"]["ref_rms_nm"],
                              "eval": gb["info"]["eval"], "pca_orientation": pca_info, "smoothing_sigma_px": SIG}
for k, v in table2.items():
    log(f"  {k:38s} r={v['height_r']:.3f} free={v.get('reference_free_r')} half={v.get('half_field_r')} "
        f"rmse={v['height_rmse_nm']:.1f}nm excl={v.get('excl_r')}")

# visual check of the hold-out masks (guard band on every block boundary)
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
for a_, (trm, tem), ttl in [(ax[0], (tr, te), "checkerboard fold 0"),
                            (ax[1], bsd.half_split(SH, region, 1, 0), "half-field fold 0")]:
    m_ = np.full(SH, np.nan)
    m_[region] = 0
    m_[trm] = 1
    m_[tem] = 2
    a_.imshow(m_, cmap="viridis", interpolation="nearest")
    a_.set_title(f"{ttl}: train (green) / test (yellow) / guard (purple)", fontsize=8)
    a_.axis("off")
save(fig, OUT / "03b_task2_holdout_masks.png")

# sensitivity of the best method to small registration errors
hbest = heights["afm_calibrated_ABR"]
sens = {}
for sh in (0, 2, 4, 8, 16):
    Hsh = ndi.shift(np.nan_to_num(H), (0, sh), order=1)
    m_ = bsd.height_metrics(hbest, Hsh, tr, te & ~incl_zone, 2, True)
    sens[f"{sh}px_{sh * p * 1000:.0f}nm"] = round(m_["pearson_r"], 3)
SUMMARY["task2_alignment_sensitivity_r_excl_inclusion"] = sens
log("alignment sensitivity", sens)

# Task-2 figure: maps, scatter, profiles
hcal = heights["afm_calibrated_ABR"]
hpca = heights["pca_curl_uncalibrated"]
hsav = d["bsd_height_saved"]


def fitted(h, ref, msk):
    P = bsd.plane_design(SH, msk, 2)
    X = np.c_[h[msk], P]
    c, *_ = np.linalg.lstsq(X, ref[msk], rcond=None)
    Pall = bsd.plane_design(SH, np.ones(SH, bool), 2)
    return (c[0] * h.ravel() + Pall @ c[1:]).reshape(SH)


Hl = np.where(region, H, np.nan)
fc_ = fitted(hcal, H, tr)
fp_ = fitted(hpca, H, tr)
fs_ = fitted(np.nan_to_num(hsav), H, tr)
vmin, vmax = np.nanpercentile(Hl, [1, 99.5])
fig = plt.figure(figsize=(17, 10))
gs = fig.add_gridspec(2, 4)
axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
show(axs[0], Hl * 1000, "AFM height (registered), nm", cmap="cividis", vmin=vmin * 1000, vmax=vmax * 1000, cbar=True)
show(axs[1], np.where(region, fc_, np.nan) * 1000, "BSD 4Q, AFM-calibrated (held-out r=%.3f)" % table2["afm_calibrated_ABR"]["height_r"],
     cmap="cividis", vmin=vmin * 1000, vmax=vmax * 1000, cbar=True)
show(axs[2], np.where(region, fp_, np.nan) * 1000, "BSD 4Q, PCA+curl uncalibrated (r=%.3f)" % table2["pca_curl_uncalibrated"]["height_r"],
     cmap="cividis", vmin=vmin * 1000, vmax=vmax * 1000, cbar=True)
show(axs[3], np.where(region, fs_, np.nan) * 1000, "Instrument SfS export, rescaled (r=%.3f, scale %.2f)" % (
    table2["instrument_saved_SfS"]["height_r"], table2["instrument_saved_SfS"]["fitted_scale"]),
     cmap="cividis", vmin=vmin * 1000, vmax=vmax * 1000, cbar=True)
for a in axs:
    a.contour(tr, [0.5], colors="w", linewidths=0.3)
# profiles: along inclusion long axis and across scratch region
ax5 = fig.add_subplot(gs[1, 0:2])
if props_i:
    r0, c0 = big.centroid
    th = big.orientation
    L = big.major_axis_length * 0.9
    tt = np.linspace(-L, L, 400)
    rr_ = r0 - np.cos(th) * tt
    cc_ = c0 - np.sin(th) * tt
    for img, lab_, st in [(np.where(in_afm, H, np.nan), "AFM", "k-"), (fc_, "BSD calibrated", "C0-"), (fp_, "BSD PCA", "C1--"), (fs_, "instrument SfS", "C2:")]:
        prof = ndi.map_coordinates(np.nan_to_num(img), [rr_, cc_], order=1)
        okp = ndi.map_coordinates(in_afm.astype(float), [rr_, cc_], order=0) > 0.5
        ax5.plot(tt[okp] * p, prof[okp] * 1000, st, label=lab_)
    axs[0].plot(cc_, rr_, "r-", lw=1)
ax5.set_xlabel("distance along inclusion axis (µm)"); ax5.set_ylabel("height (nm)"); ax5.legend(fontsize=8)
ax5.set_title("Line profile through the inclusion", fontsize=9)
ax6 = fig.add_subplot(gs[1, 2])
names = [n for n in table2 if not n.startswith(("AFM_", "background"))]
x = np.arange(len(names))
ax6.bar(x - 0.27, [table2[n]["reference_free_r"] for n in names], 0.27, label="nothing fitted to AFM")
ax6.bar(x, [table2[n]["height_r"] for n in names], 0.27, label="AFM-levelled, checkerboard")
ax6.bar(x + 0.27, [table2[n]["half_field_reference_free_r"] for n in names], 0.27,
        label="new field: model from other half, nothing fitted here")
ax6.axhline(table2["background_only_quadratic"]["height_r"], color="C3", ls="--", label="quadratic background only")
ax6.axhline(table2["AFM_retrace_vs_trace_(noise_floor)"]["height_r"], color="k", ls=":", label="AFM trace vs retrace")
ax6.set_xticks(x); ax6.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=6)
ax6.set_ylabel("held-out Pearson r vs AFM"); ax6.legend(fontsize=6, loc="lower right"); ax6.set_ylim(-0.7, 1.05)
ax7 = fig.add_subplot(gs[1, 3])
mm = te & ~incl_zone & dec["reliable"]
sub = np.random.default_rng(0).choice(np.flatnonzero(mm), 20000, replace=False)
ax7.hexbin(gxr.ravel()[sub], best_slopes[0].ravel()[sub], gridsize=60, bins="log", cmap="Blues")
lim = np.percentile(np.abs(gxr.ravel()[sub]), 99)
ax7.plot([-lim, lim], [-lim, lim], "r--", lw=1)
ax7.set_xlim(-lim, lim); ax7.set_ylim(-lim, lim)
ax7.set_xlabel("AFM slope dz/dx"); ax7.set_ylabel("BSD-predicted dz/dx (held-out)")
ax7.set_title("Slope agreement, held-out, excl. inclusion", fontsize=9)
save(fig, OUT / "03_task2_bsd_vs_afm.png")
np.savez_compressed(OUT / "cache_t2.npz", hcal=hcal, gxc=best_slopes[0], gyc=best_slopes[1], incl_sem=incl_sem)
dump_json(SUMMARY, OUT / "summary_stage2.json")
log("stage 2 done")

# =========================================================== 4. Survey feature detection (SE + BSD only)
log("Survey feature detection")
objects = []
# inclusion(s): large dark compact objects in BSD sum
objects += features.object_table([q_ for q_ in props_i if q_.area >= 2000], sf, kind="inclusion/pit (large)",
                                 support=["BSD sum dark", "SE bright rim"])
# small pits: small dark blobs
lab_s, props_s = features.blobs(S, -1, sigma=1.5, z_thresh=5, min_area=15, mask=vb & ~ndi.binary_dilation(incl_sem, iterations=10))
props_s = [q_ for q_ in props_s if q_.area < 2000]
objects += features.object_table(props_s, sf, kind="small pit", support=["BSD sum dark"])
# bright particles: bright compact objects in SE
lab_b, props_b = features.blobs(d["se"], +1, sigma=1.5, z_thresh=6, min_area=15, mask=vb & ~ndi.binary_dilation(incl_sem, iterations=25))
props_b = [q_ for q_ in props_b if q_.area < 1500]
objects += features.object_table(props_b, sf, kind="bright particle/edge", support=["SE bright"])
# scratches: dark ridges in BSD sum
tub, ridge_bw, segs = features.ridges(S, sigmas=(1, 2, 3), polarity=-1, thresh_pct=96, mask=vb & ~incl_zone, min_len=60)
scr = features.segment_orientation_stats(segs)
SUMMARY["survey_features"] = {
    "counts": {"inclusion": sum(o["kind"].startswith("inclusion") for o in objects),
               "small_pits": len(props_s), "bright_particles": len(props_b), "scratch_segments": scr["n"]},
    "scratches": {"total_length_um": scr.get("total_length_px", 0) * p,
                  "dominant_orientations_deg": scr.get("dominant_orientations_deg")},
    "inclusion": objects[0] if objects and objects[0]["kind"].startswith("inclusion") else None,
}
log("features", SUMMARY["survey_features"]["counts"])

# =========================================================== 5. Task 1: explain the contrast
log("Task 1: contrast attribution")
rr_, cc_ = np.mgrid[0:SH[0], 0:SH[1]]
wx_, wy_ = sf.to_world(cc_, rr_)
ecol, erow = ef.to_pix(wx_ - eds_shift[0], wy_ - eds_shift[1])
ecol = np.round(ecol).astype(int)
erow = np.round(erow).astype(int)
inside_e = (ecol >= 0) & (ecol < ef.shape[1]) & (erow >= 0) & (erow < ef.shape[0])
eidx = np.where(inside_e, erow * ef.shape[1] + ecol, -1)
NE_ = ef.shape[0] * ef.shape[1]
slope_mag2 = gxr ** 2 + gyr ** 2
lapH = ndi.laplace(Hs) / p ** 2


def agg(img, msk):
    m = msk & (eidx >= 0) & np.isfinite(img)
    cnt = np.bincount(eidx[m], minlength=NE_)
    sm = np.bincount(eidx[m], weights=img[m], minlength=NE_)
    sm2 = np.bincount(eidx[m], weights=img[m] ** 2, minlength=NE_)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sm / cnt
        var = sm2 / cnt - mean ** 2
    return mean.reshape(ef.shape), np.sqrt(np.maximum(var, 0)).reshape(ef.shape), cnt.reshape(ef.shape)


fullpx = (ef.px / sf.px) * (ef.py / sf.py)
base = in_afm & vb
Sm, Ssd, cnt = agg(S, base)
SEm, SEsd, _ = agg(d["se"], base)
COm, _, _ = agg(d["bsd_composition"], base)
Hm_, Hsd, _ = agg(np.where(in_afm, H, np.nan), base)
SLm, _, _ = agg(slope_mag2, base)
LPm, _, _ = agg(lapH, base)
Am, _, _ = agg(feats[0], base)
Bm, _, _ = agg(feats[1], base)
Rm, _, _ = agg(feats[2], base)
okE = cnt > 0.8 * fullpx
Y = {"BSD_sum": Sm, "SE": SEm, "BSD_composition_channel": COm, "EDS_total_counts": tot}
X_chem = [fcu3]
X_geom = [Hm_, np.sqrt(SLm), LPm, Hsd]
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

bi = (np.arange(ef.shape[0])[:, None] * 4 // ef.shape[0]) + 0 * np.arange(ef.shape[1])[None, :]
rows_ok = np.nonzero(okE)
# blocks over the valid EDS-pixel bounding box
r0e, r1e, c0e, c1e = rows_ok[0].min(), rows_ok[0].max() + 1, rows_ok[1].min(), rows_ok[1].max() + 1
RR, CC = np.mgrid[0:ef.shape[0], 0:ef.shape[1]]
blk = (np.clip((RR - r0e) * 4 // (r1e - r0e), 0, 3) * 4 + np.clip((CC - c0e) * 4 // (c1e - c0e), 0, 3))


def cv_r2(y, Xs, model="lin"):
    """Block-CV R^2 with a smooth position trend always included as nuisance.

    Returns R^2 of (trend + Xs) and of trend alone; the gain is the variance
    that the feature set explains beyond large-scale shading/drift.
    """
    m = okE & np.isfinite(y) & np.all([np.isfinite(x) for x in Xs], 0) if Xs else okE & np.isfinite(y)
    rr0, cc0 = np.nonzero(m)
    rn, cn = rr0 / ef.shape[0], cc0 / ef.shape[1]
    trend = np.stack([rn, cn, rn * rn, rn * cn, cn * cn], 1)
    Xv = np.c_[trend, np.stack([x[m] for x in Xs], 1)] if Xs else trend
    yv = y[m]
    b = blk[m]
    pred = np.zeros_like(yv)
    for k in np.unique(b):
        trm, tem = b != k, b == k
        mdl = (RandomForestRegressor(300, min_samples_leaf=5, random_state=0, n_jobs=-1) if model == "rf"
               else LinearRegression())
        mdl.fit(Xv[trm], yv[trm])
        pred[tem] = mdl.predict(Xv[tem])
    return float(1 - np.mean((pred - yv) ** 2) / np.var(yv))


t1 = {}
for yn, y in Y.items():
    t1[yn] = {"trend_only": {"linear_r2": cv_r2(y, [], "lin")}}
    for fs_name, Xs in [("chemistry_only", X_chem), ("geometry_only", X_geom), ("chemistry+geometry", X_chem + X_geom)]:
        t1[yn][fs_name] = {"linear_r2": cv_r2(y, Xs, "lin"), "rf_r2": cv_r2(y, Xs, "rf")}
    base_ = t1[yn]["trend_only"]["linear_r2"]
    for k in ("chemistry_only", "geometry_only", "chemistry+geometry"):
        t1[yn][k]["gain_over_trend_linear"] = t1[yn][k]["linear_r2"] - base_
    log(" ", yn, {k: round(v["linear_r2"], 3) for k, v in t1[yn].items()})
SUMMARY["task1_variance_explained_cv"] = {
    "grid": "EDS pixels (0.444 µm) inside AFM overlap; 4x4 spatial block cross-validation; quadratic position trend always included",
    "geometry_features": ["AFM mean height", "AFM rms slope", "AFM mean Laplacian", "AFM height s.d. in footprint"],
    "chemistry_features": ["EDS Cu wt fraction (3x3)"], "results": t1}

# native-scale (SEM grid) contrast decomposition, block CV over 4x4 blocks
ssub = np.flatnonzero((region & dec["reliable"]).ravel())
ssub = np.random.default_rng(2).choice(ssub, min(80000, len(ssub)), replace=False)
blk_s = bsd.block_split(SH, region, 4, 0)[0].ravel()[ssub]  # parity mask as 2-fold split
Hhp = (Hs - ndi.gaussian_filter(Hs, 40)).ravel()[ssub]
Xg = np.stack([np.sqrt(slope_mag2).ravel()[ssub], lapH.ravel()[ssub], Hhp, gxr.ravel()[ssub], gyr.ravel()[ssub]], 1)
Xc = eds_to_sem_grid(fcu3, 1).ravel()[ssub][:, None]
native = {}
for yn, yimg in [("SE", d["se"]), ("BSD_sum", S)]:
    yv = ndi.gaussian_filter(np.nan_to_num(yimg), SIG).ravel()[ssub]
    native[yn] = {}
    for fsn, Xf in [("chemistry_only", Xc), ("geometry_only", Xg), ("chemistry+geometry", np.c_[Xc, Xg])]:
        r2s = []
        for fold in (0, 1):
            trm = blk_s if fold == 0 else ~blk_s
            mdl = RandomForestRegressor(200, min_samples_leaf=20, random_state=0, n_jobs=-1).fit(Xf[trm], yv[trm])
            pr_ = mdl.predict(Xf[~trm])
            r2s.append(1 - np.mean((pr_ - yv[~trm]) ** 2) / np.var(yv[~trm]))
        native[yn][fsn] = float(np.mean(r2s))
    log("  native-scale", yn, {k: round(v, 3) for k, v in native[yn].items()})
SUMMARY["task1_variance_explained_native_scale"] = {
    "grid": "SEM pixels (28 nm, smoothed sigma=2 px), 2-fold checkerboard of 4x4 blocks, random forest",
    "geometry_features": ["AFM slope magnitude", "AFM Laplacian", "AFM height (high-pass)", "dz/dx", "dz/dy"],
    "chemistry_features": ["EDS Cu fraction (upsampled; true resolution 0.44 µm)"], "results_r2": native}

# can survey channels alone predict the phase?  (RF classifier, block CV)
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
lab_ph = phase.copy()
msk = okE & (lab_ph >= 0)
Xsv = np.stack([Sm, SEm, COm, Ssd, SEsd, Am, Bm, Rm], -1)
predp = np.full(lab_ph.shape, -1)
for k in np.unique(blk[msk]):
    trm = msk & (blk != k)
    tem = msk & (blk == k)
    if tem.sum() == 0 or len(np.unique(lab_ph[trm])) < 2:
        continue
    clf = RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(Xsv[trm], lab_ph[trm])
    predp[tem] = clf.predict(Xsv[tem])
ev = msk & (predp >= 0)
bal_raw = balanced_accuracy_score(lab_ph[ev], predp[ev])
# same classifier after removing a quadratic position trend from every survey feature
RRn, CCn = RR / ef.shape[0], CC / ef.shape[1]
Tq = np.stack([np.ones_like(RRn), RRn, CCn, RRn ** 2, RRn * CCn, CCn ** 2], -1)
Xdt = Xsv.copy()
for f_ in range(Xsv.shape[-1]):
    cf_, *_ = np.linalg.lstsq(Tq[okE], Xsv[..., f_][okE], rcond=None)
    Xdt[..., f_] = Xsv[..., f_] - Tq @ cf_
predp2 = np.full(lab_ph.shape, -1)
for k in np.unique(blk[msk]):
    trm = msk & (blk != k)
    tem = msk & (blk == k)
    if tem.sum() == 0 or len(np.unique(lab_ph[trm])) < 2:
        continue
    clf = RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(Xdt[trm], lab_ph[trm])
    predp2[tem] = clf.predict(Xdt[tem])
ev2 = msk & (predp2 >= 0)
bal = balanced_accuracy_score(lab_ph[ev2], predp2[ev2])
# alpha vs beta mean BSD sum and SE difference (effect size)
inter_a = ndi.binary_erosion(phase == 1, iterations=2) & okE
inter_b = ndi.binary_erosion(phase == 0, iterations=2) & okE
dS = (np.nanmean(Sm[inter_a]) - np.nanmean(Sm[inter_b])) / np.nanstd(Sm[okE])
dSE = (np.nanmean(SEm[inter_a]) - np.nanmean(SEm[inter_b])) / np.nanstd(SEm[okE])
# differential polishing: alpha vs beta AFM height (block bootstrap over 4x4 blocks)
dh = []
rng = np.random.default_rng(0)
blocks_present = np.unique(blk[okE])
for _ in range(500):
    bs = rng.choice(blocks_present, len(blocks_present))
    wa = np.concatenate([Hm_[inter_a & (blk == b_)] for b_ in bs])
    wb = np.concatenate([Hm_[inter_b & (blk == b_)] for b_ in bs])
    if len(wa) and len(wb):
        dh.append(np.nanmean(wa) - np.nanmean(wb))
dh0 = np.nanmean(Hm_[inter_a]) - np.nanmean(Hm_[inter_b])
SUMMARY["task1_phase_visibility"] = {
    "survey_only_phase_classifier_balanced_accuracy_blockCV_raw": float(bal_raw),
    "survey_only_phase_classifier_balanced_accuracy_blockCV_detrended": float(bal),
    "chance": 0.5,
    "alpha_minus_beta_effect_size_BSD_sum_sd_units": float(dS),
    "alpha_minus_beta_effect_size_SE_sd_units": float(dSE),
    "alpha_minus_beta_AFM_height_nm": float(dh0 * 1000),
    "alpha_minus_beta_AFM_height_95CI_nm": [float(np.percentile(dh, 2.5) * 1000), float(np.percentile(dh, 97.5) * 1000)],
    "mean_Z_difference_alpha_beta": float((mu3[1] - mu3[0]) * (29 - 30) * -1),
}
log("phase from survey: balanced acc raw", round(bal_raw, 3), "detrended", round(bal, 3), "dS", round(dS, 3), "dSE", round(dSE, 3), "dH nm", round(dh0 * 1000, 2), np.percentile(dh, [2.5, 97.5]) * 1000)

# ---- ROI-level verdicts: survey-only and full evidence (permutation-calibrated z)
from fsw import stats  # noqa: E402
slope_mag_bsd = ndi.gaussian_filter(np.hypot(gxp, gyp), 2)  # uncalibrated PCA slopes (survey only)
# survey composition evidence: BSD-sum contrast evaluated on LOW-SLOPE pixels only
# (topographic BSE contrast concentrates on slopes/edges; Z contrast persists on flats)
flat_px = slope_mag_bsd < np.nanpercentile(slope_mag_bsd[region], 60)
S_sm = ndi.gaussian_filter(np.nan_to_num(S), SIG)
h_survey = hpca - ndi.gaussian_filter(hpca, 60)  # uncalibrated PCA height, survey only, band-limited
validS = vb & dec["reliable"]
fcu_sem = eds_to_sem_grid(fcu3, 1)
H_val = in_afm & vb


def roi_evidence(mask, name, kind):
    out = {"roi": name, "kind": kind, "area_um2": float(mask.sum() * p * p)}
    rr0, cc0 = np.nonzero(mask)
    x, y = sf.to_world(cc0.mean(), rr0.mean())
    out["x_um"], out["y_um"] = float(x), float(y)
    out["size_um"] = float(max(np.ptp(rr0), np.ptp(cc0)) * p)
    # --- survey-only (SE/BSD) evidence
    o, z1, _ = stats.perm_z(slope_mag_bsd, mask, validS)
    o2, z2, _ = stats.perm_z(h_survey, mask, validS)
    out["survey_relief_z"] = float(np.nanmax([abs(z1), abs(z2)]))
    out["survey_relief_components"] = {"slope_magnitude_z": z1, "uncalibrated_bsd_height_abs_z": abs(z2)}
    nflat = (mask & flat_px).sum()
    if nflat >= max(20, 0.3 * mask.sum()):
        o, z, _ = stats.perm_z(S_sm, mask, validS, pixel_subset=flat_px)
        out["survey_flat_bsd_contrast_z"] = z
    else:
        out["survey_flat_bsd_contrast_z"] = None
        out["survey_note"] = "ROI is edge/slope dominated; BSD Z-contrast cannot be separated from relief"
    # --- EDS chemistry (resolution-aware)
    n_eds = len(np.unique(eidx[mask & (eidx >= 0)]))
    out["eds_pixels_in_roi"] = int(n_eds)
    width_um = 2 * ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1].max() * p
    out["width_um"] = float(width_um)
    if n_eds >= 4 and width_um >= 2 * ef.px:
        o, z, _ = stats.perm_z(fcu_sem, mask, vb, inner=8, outer=25)
        out["eds_dCu_wt%"] = float(o * 100)
        out["eds_chem_z"] = z
        out["eds_Cu_wt%"] = float(np.nanmean(fcu_sem[mask]) * 100)
    else:
        out["eds_chem_z"] = None
        out["eds_note"] = "ROI narrower than EDS sampling (0.44 µm px); chemistry unresolved at this scale"
        out["eds_Cu_wt%_local"] = float(np.nanmean(fcu_sem[mask]) * 100)
    # --- AFM relief
    if np.isfinite(H[mask]).mean() > 0.8:
        o, z, _ = stats.perm_z(np.where(in_afm, H, np.nan), mask, H_val)
        out["afm_dH_nm"] = float(o * 1000)
        out["afm_relief_z"] = z
        out["afm_Sq_roi_nm"] = float(np.nanstd(H[mask]) * 1000)
    else:
        out["afm_relief_z"] = None

    def sig(v):
        return v is not None and np.isfinite(v) and abs(v) > 3

    rs, cs_ = sig(out["survey_relief_z"]), sig(out["survey_flat_bsd_contrast_z"])
    out["survey_verdict"] = ("relief + Z-contrast" if rs and cs_ else "relief" if rs else
                             "Z-contrast (composition-like)" if cs_ else
                             ("unresolved" if out["survey_flat_bsd_contrast_z"] is None else "no significant contrast"))
    rf, cf = sig(out.get("afm_relief_z")), sig(out.get("eds_chem_z"))
    if out.get("eds_chem_z") is None and out.get("afm_relief_z") is None:
        out["full_verdict"], out["full_confidence"] = "unresolved", "low"
    elif rf and cf:
        out["full_verdict"], out["full_confidence"] = "composition + relief", "high"
    elif rf:
        out["full_verdict"] = "relief"
        out["full_confidence"] = "high" if out.get("eds_chem_z") is not None else "medium (chemistry below EDS sampling)"
    elif cf:
        out["full_verdict"] = "composition"
        out["full_confidence"] = "high" if out.get("afm_relief_z") is not None else "medium (relief not measured)"
    else:
        out["full_verdict"], out["full_confidence"] = "no significant contrast source", "medium"
    out["survey_agrees_with_full"] = (("relief" in out["survey_verdict"]) == ("relief" in out["full_verdict"]))
    rec = []
    if out.get("eds_chem_z") is None:
        rec.append("feature narrower than EDS sampling: low-kV EDS point spectrum on the feature + one off-feature reference")
    if out.get("afm_relief_z") is None:
        rec.append("AFM window to confirm relief")
    out["follow_up"] = rec
    return out


rois = []
if incl_sem.any():
    rois.append(roi_evidence(incl_sem, "inclusion", "inclusion/pit"))
segs_sorted = sorted(segs, key=lambda s_: -np.hypot(s_[1][0] - s_[0][0], s_[1][1] - s_[0][1]))
from skimage.draw import line as draw_line  # noqa: E402
k_ = 0
for s_ in segs_sorted:
    (c0_, r0_), (c1_, r1_) = s_
    mline = np.zeros(SH, bool)
    rrl, ccl = draw_line(r0_, c0_, r1_, c1_)
    mline[rrl, ccl] = True
    # snap to the ridge response: keep the dilated line pixels that are on the detected ridge mask
    mline = ndi.binary_dilation(mline, iterations=3) & ndi.binary_dilation(ridge_bw, iterations=1) & vb
    if mline.sum() < 30 or np.isfinite(H[mline]).mean() < 0.9:
        continue
    rois.append(roi_evidence(mline, f"scratch_{k_}", "scratch"))
    k_ += 1
    if k_ >= 4:
        break
for j_, q_ in enumerate(sorted(props_s, key=lambda q: -q.area)[:4]):
    m_ = lab_s == q_.label
    if np.isfinite(H[m_]).mean() > 0.9:
        rois.append(roi_evidence(ndi.binary_dilation(m_, iterations=1), f"pit_{j_}", "small pit"))
for j_, q_ in enumerate(sorted(props_b, key=lambda q: -q.area)[:3]):
    m_ = lab_b == q_.label
    if np.isfinite(H[m_]).mean() > 0.9:
        rois.append(roi_evidence(ndi.binary_dilation(m_, iterations=1), f"particle_{j_}", "bright particle"))
alpha_sem = eds_to_sem_grid((phase == 1).astype(float), 0) > 0.5
beta_sem = eds_to_sem_grid((phase == 0).astype(float), 0) > 0.5
a_int = ndi.binary_erosion(alpha_sem, iterations=20) & in_afm & ~incl_zone
b_int = ndi.binary_erosion(beta_sem, iterations=20) & in_afm & ~incl_zone
# phase interiors: compared with the other phase (block bootstrap), not with a ring
ev_ = {"roi": "alpha interior vs beta interior", "kind": "phase", "area_um2": float(a_int.sum() * p * p),
       "eds_dCu_wt%": float((mu3[1] - mu3[0]) * 100),
       "eds_chem_z": float((mu3[1] - mu3[0]) / np.sqrt(sd3[0] ** 2 + sd3[1] ** 2)),
       "afm_dH_nm": float(dh0 * 1000), "afm_dH_95CI_nm": [float(np.percentile(dh, 2.5) * 1000), float(np.percentile(dh, 97.5) * 1000)],
       "survey_bsd_effect_size_sd": float(dS), "survey_phase_classifier_bal_acc": float(bal)}
ci_ = ev_["afm_dH_95CI_nm"]
relief_sig = (ci_[0] > 0) or (ci_[1] < 0)
ev_["full_verdict"] = ("composition + relief (differential polishing)" if relief_sig else
                       "composition; no resolved mean phase-height difference "
                       f"(95% CI {ci_[0]:+.0f} to {ci_[1]:+.0f} nm, which still allows physically meaningful relief)")
ev_["full_confidence"] = "high for composition; relief undetermined at the +-20 nm level"
ev_["survey_verdict"] = ("weak Z-contrast: alpha darker in BSD sum (lower mean Z), classifier %.0f%% balanced accuracy" % (bal * 100))
ev_["follow_up"] = ["EDS map needed for reliable phase labels at boundaries (survey alone ~%.0f%%)" % (bal * 100)]
rois.append(ev_)
SUMMARY["task1_roi_verdicts"] = rois
for r_ in rois:
    log(f"  {r_['roi']:30s} survey: {r_['survey_verdict'][:40]:40s} full: {r_['full_verdict']:32s} "
        f"relief z={r_.get('afm_relief_z')} chem z={r_.get('eds_chem_z')} s_rel={r_.get('survey_relief_z')} s_Z={r_.get('survey_flat_bsd_contrast_z')}")
dump_json(SUMMARY, OUT / "summary_stage3.json")
np.savez_compressed(OUT / "cache_t1.npz", slope_mag_bsd=slope_mag_bsd, alpha_sem=alpha_sem, beta_sem=beta_sem)
log("stage 3 done")

# =========================================================== 6. Task 3: request -> ranked ROIs -> plan
log("Task 3: query-driven measurement planning (replay)")
QUERY = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"
q = planner.parse_query(QUERY)
WIN_UM, STRIDE_UM = 2.0, 1.0
wpx = int(round(WIN_UM / p))
spx = int(round(STRIDE_UM / p))
cands = []
fcu_sem_raw = eds_to_sem_grid(fcu, 1)
for r0 in range(0, SH[0] - wpx + 1, spx):
    for c0 in range(0, SH[1] - wpx + 1, spx):
        sl = (slice(r0, r0 + wpx), slice(c0, c0 + wpx))
        if not in_afm[sl].all() or not vb[sl].all():
            continue
        hw = H[sl]
        rough = afm.roughness(hw)["Sq"] * 1000  # nm, plane-levelled window
        rough_ret = afm.roughness(Hret[sl])["Sq"] * 1000 if np.isfinite(Hret[sl]).all() else np.nan
        cu = float(np.mean(fcu_sem_raw[sl]))
        sv = [np.sqrt(np.mean(slope_mag_bsd[sl] ** 2)), np.std(h_survey[sl]), np.std(S[sl]), np.std(d["se"][sl]),
              ridge_bw[sl].mean(), float(np.mean(S[sl]))]
        x, y = sf.to_world(c0 + wpx / 2, r0 + wpx / 2)
        cands.append((x, y, c0, r0, cu, rough, rough_ret, *sv))
cands = np.array(cands)
xy_all = cands[:, :2]
survey_names = ["bsd_slope_rms", "bsd_height_std", "bsd_sum_std", "se_std", "scratch_density", "bsd_sum_mean"]

# --- measurement model: the replay reveals exactly what it charges for
EDS_DWELL_S = float(np.median(d["eds_live_time"]))      # live time per EDS map pixel (metadata, 0.5 s)
N_EDS_PX = (WIN_UM / ef.px) ** 2                         # EDS mini-map over the 2 µm window at the map pitch
EDS_OVERHEAD_S = 10.0                                    # stage move + acquisition start (assumption)
AFM_LINE_S = 2.0         # trace+retrace line time: metadata afm_surfaceSpeed 24.0 µm/s over a 24.0 µm line (0.5 Hz)
AFM_LINES = 64           # 2 µm / 64 = 31 nm pixels, finer than the 48 nm sampling the Sq truth comes from
AFM_OVERHEAD_S = 60.0    # approach, engage, withdraw (assumption)
COST = {"cu": N_EDS_PX * EDS_DWELL_S + EDS_OVERHEAD_S, "relief": AFM_LINES * AFM_LINE_S + AFM_OVERHEAD_S}
cu_noise = float(np.median(fcu_sd) / np.sqrt(N_EDS_PX))  # window mean of N_EDS_PX independent map pixels

# --- two-fold cross-fitting: thresholds from one half, replay on the other, then swap
cu_all, sq_all, sqr_all = cands[:, 4], cands[:, 5], cands[:, 6]
budgets = np.arange(0, 3601, 120.0)
N_SEEDS = 20


def task3_fold(cal, ev):
    sq_noise = float(np.nanstd(sq_all[cal] - sqr_all[cal]) / np.sqrt(2))
    relief_thr = float(max(np.percentile(sq_all[cal], 75), 3 * sq_noise))
    mu_c, _, _, _ = eds.gmm_1d(cu_all[cal])
    thr_cu_cal = float(0.5 * (mu_c[0] + mu_c[1]))
    cs_ = planner.CandidateSet(
        xy_um=xy_all[ev], size_um=WIN_UM, survey=cands[ev, 7:], survey_names=survey_names,
        hidden={"cu": cu_all[ev], "relief": sq_all[ev]}, hidden_noise={"cu": cu_noise, "relief": sq_noise},
        cost_s=COST, thresholds={"cu": ("high", thr_cu_cal), "relief": ("high", relief_thr)},
        se_contrast=cands[ev, 7 + 3])
    # relief prior from the survey only: rank of the BSD relief proxy (no AFM used)
    sv_ = cs_.survey
    proxy = np.argsort(np.argsort(sv_[:, 0] + sv_[:, 1] / (sv_[:, 1].std() + 1e-9) * sv_[:, 0].std()))
    pri = {"relief": 0.05 + 0.9 * proxy / (len(proxy) - 1), "cu": np.full(cs_.n, 0.5)}
    cmp_f = planner.compare_policies(cs_, budgets, priors=pri, n_seeds=N_SEEDS)
    info = {"n_calibration": int(len(cal)), "n_evaluation": int(len(ev)),
            "n_targets": int(sum(cs_.is_target(i) for i in range(cs_.n))),
            "Cu_threshold_wt_frac": thr_cu_cal, "relief_threshold_nm": relief_thr, "relief_noise_nm": sq_noise,
            "relief_prior_vs_truth_spearman": float(np.corrcoef(proxy, np.argsort(np.argsort(cs_.hidden["relief"])))[0, 1])}
    return cs_, cmp_f, info, pri


folds, x_split = planner.calibration_folds(xy_all, WIN_UM, axis=0)
F3 = [task3_fold(c_, e_) for c_, e_ in folds]
cmp_ = planner.merge_folds([f_[1] for f_ in F3])
cs, priors = F3[0][0], F3[0][3]
ev = folds[0][1]
xy = cs.xy_um
n_targets = int(sum(f_[2]["n_targets"] for f_ in F3))
summ = planner.summarise(cmp_, budgets, n_targets)
SUMMARY["task3"] = {
    "query": QUERY, "parsed": q, "window_um": WIN_UM, "stride_um": STRIDE_UM, "n_candidate_windows": int(len(cands)),
    "design": f"two-fold cross-fitting at x = {x_split:.1f} µm: thresholds from one half, replay on the other half, then "
              "roles swapped; windows crossing the split are dropped; 20 paired noise seeds per fold (every policy sees "
              "the same noisy value for the same measurement)",
    "folds": [f_[2] for f_ in F3],
    "target_definition": {"Cu-rich": "window mean Cu wt fraction >= 2-component GMM midpoint of the calibration half",
                          "notable relief": f"AFM Sq (plane-levelled {WIN_UM} µm window) >= 75th pct of the calibration "
                                            "half and >= 3x trace/retrace noise"},
    "measurement_model": {
        "EDS": f"mini-map of the window: {N_EDS_PX:.0f} px x {EDS_DWELL_S:.2f} s live + {EDS_OVERHEAD_S:.0f} s = {COST['cu']:.0f} s; "
               f"reveals the window-mean Cu with sd {cu_noise * 100:.2f} wt%",
        "AFM": f"{WIN_UM:.0f} µm window, {AFM_LINES} lines x {AFM_LINE_S:.0f} s + {AFM_OVERHEAD_S:.0f} s = {COST['relief']:.0f} s; "
               "reveals Sq with the trace/retrace noise",
        "assumptions": "overheads (10 s EDS, 60 s AFM) are assumed, not from metadata"},
    "costs_s": COST, "n_true_targets_scored": n_targets, "policy_comparison": summ}
log("Task3 targets", n_targets, {k: (round(v["auc_norm_mean"], 2), v.get("paired_auc_diff_vs_bayes"))
                                 for k, v in summ.items() if isinstance(v, dict)})

# recommendation list from the proposed policy (seed 0, 1 h budget)
run = cmp_["bayes"]["runs"][0]
recs = []
for rank, i in enumerate(run["confirmed"]):
    recs.append({"rank": rank + 1, "x_um": float(xy[i, 0]), "y_um": float(xy[i, 1]), "scan_size_um": WIN_UM,
                 "status": "confirmed during plan (EDS mini-map + AFM window)",
                 "measured_Cu_wt%": float(run["revealed"]["cu"][i] * 100),
                 "measured_Sq_nm": float(run["revealed"]["relief"][i]),
                 "true_target": cs.is_target(i),
                 "recommendation": f"AFM roughness: {WIN_UM:.0f}x{WIN_UM:.0f} µm, {AFM_LINES}x{AFM_LINES} px at 0.5 Hz "
                                   f"({COST['relief']:.0f} s), plane levelling, report Sq/Sa; keep the window "
                                   ">= 0.3 µm from the alpha/beta boundary"})
Pfin = run["final_P"]
meas = set(run["revealed"]["cu"]) | set(run["revealed"]["relief"])
order_un = [i for i in np.argsort(-Pfin) if i not in meas]
for i in order_un[:3]:
    recs.append({"rank": None, "x_um": float(xy[i, 0]), "y_um": float(xy[i, 1]), "scan_size_um": WIN_UM,
                 "status": "predicted (not yet measured)", "P_target": float(Pfin[i]), "true_target": cs.is_target(i),
                 "recommendation": f"EDS mini-map first ({COST['cu']:.0f} s), then AFM if Cu-rich"})
unc = [i for i in np.argsort(np.abs(Pfin - 0.5)) if i not in meas][0]
recs.append({"rank": None, "x_um": float(xy[unc, 0]), "y_um": float(xy[unc, 1]), "status": "UNRESOLVED example",
             "P_target": float(Pfin[unc]), "true_target": cs.is_target(unc),
             "reason": "window straddles the predicted alpha/beta boundary and survey relief proxy is mid-ranked; "
                       "the survey cannot decide - abstain and request a paired EDS + AFM measurement"})
SUMMARY["task3_recommendations"] = recs
cands = cands[ev]  # for the figures below: evaluation half only

fig, ax = plt.subplots(1, 3, figsize=(18, 6))
for pol, col in [("bayes", "C3"), ("se_only", "C1"), ("grid", "C2"), ("random", "C0")]:
    m_, s_ = np.array(cmp_[pol]["mean"]), np.array(cmp_[pol]["sd"])
    ax[0].plot(budgets / 60, m_, color=col, label=pol)
    ax[0].fill_between(budgets / 60, m_ - s_, m_ + s_, color=col, alpha=0.15)
ax[0].axvline(0, color="none")
ax[0].set_xlabel("acquisition time budget (min)"); ax[0].set_ylabel("confirmed true targets (distinct ROIs)")
ax[0].set_title(f"Replay: 2 cross-fit folds x {N_SEEDS} paired noise seeds (mean ± sd)\n"
                f"{n_targets} true target windows scored in total", fontsize=9); ax[0].legend()
ext = None
show(ax[1], R.highpass(S, 6), "Ranked ROIs on BSD survey (red = confirmed, cyan = predicted)")
ax[1].contour(alpha_sem & vb, [0.5], colors="orange", linewidths=1)
for r_ in recs:
    c_, rr__ = sf.to_pix(r_["x_um"], r_["y_um"])
    col = "r" if r_["status"].startswith("confirmed") else ("y" if "UNRES" in r_["status"] else "c")
    ax[1].add_patch(plt.Rectangle((c_ - wpx / 2, rr__ - wpx / 2), wpx, wpx, fill=False, ec=col, lw=1.5))
    if r_["rank"]:
        ax[1].text(c_, rr__, str(r_["rank"]), color=col, ha="center", va="center", fontsize=8, weight="bold")
ax[1].contour(in_afm, [0.5], colors="w", linewidths=0.6)
ax[1].axvline(sf.to_pix(x_split, 0)[0], color="w", ls="--", lw=1)
truth = np.zeros(SH)
for i in range(cs.n):
    if cs.is_target(i):
        c0_, r0_ = int(cands[i, 2]), int(cands[i, 3])
        truth[r0_:r0_ + wpx, c0_:c0_ + wpx] += 1
show(ax[2], np.where(in_afm, truth, np.nan), "Ground truth target density (hidden from planner)", cmap="magma")
ax[2].contour(alpha_sem & vb, [0.5], colors="orange", linewidths=1)
save(fig, OUT / "05_task3_planning.png")

# =========================================================== 7. overview figures for Task 1 / features
fig, ax = plt.subplots(2, 3, figsize=(17, 11))
show(ax[0, 0], d["se"], "SE survey + detected features")
ax[0, 0].contour(incl_sem, [0.5], colors="r", linewidths=1.2)
for q_ in props_s:
    ax[0, 0].plot(q_.centroid[1], q_.centroid[0], "c.", ms=3)
for q_ in props_b:
    ax[0, 0].plot(q_.centroid[1], q_.centroid[0], "y+", ms=6)
for (c0_, r0_), (c1_, r1_) in segs:
    ax[0, 0].plot([c0_, c1_], [r0_, r1_], "m-", lw=0.8)
scalebar(ax[0, 0], p, 5, shape=SH)
show(ax[0, 1], np.where(vb, fcu_sem_raw * 100, np.nan), "EDS Cu wt% registered to SEM (0.44 µm sampling)", cmap="viridis", cbar=True)
ax[0, 1].contour(incl_sem, [0.5], colors="r", linewidths=1)
ax[0, 1].contour(in_afm, [0.5], colors="w", linewidths=0.6)
# contrast-source map: relief evidence (survey BSD slopes) vs composition (EDS phase), per SEM pixel
rel = np.clip((slope_mag_bsd - sm_med) / (4 * sm_mad + 1e-9), 0, 1) if (sm_mad := 1.4826 * np.nanmedian(np.abs(slope_mag_bsd[region] - (sm_med := np.nanmedian(slope_mag_bsd[region]))))) else 0
rgb = np.zeros(SH + (3,))
rgb[..., 0] = rel
rgb[..., 1] = 0.6 * alpha_sem
rgb[..., 2] = 0.6 * beta_sem
ax[0, 2].imshow(np.where(vb[..., None], rgb, 1)); ax[0, 2].set_xticks([]); ax[0, 2].set_yticks([])
ax[0, 2].set_title("Contrast source map: red = relief (BSD slopes),\ngreen = alpha / blue = beta composition (EDS)", fontsize=9)
names_ = ["trend_only", "chemistry_only", "geometry_only", "chemistry+geometry"]
for j_, yn in enumerate(["BSD_sum", "SE"]):
    vals = [SUMMARY["task1_variance_explained_native_scale"]["results_r2"][yn].get(n_, 0) if n_ != "trend_only" else 0 for n_ in names_[1:]]
    ax[1, 0].bar(np.arange(3) + 0.35 * j_, vals, 0.35, label=yn)
ax[1, 0].set_xticks(np.arange(3) + 0.17); ax[1, 0].set_xticklabels(names_[1:], fontsize=8)
ax[1, 0].set_ylabel("held-out R² (native scale)"); ax[1, 0].legend(); ax[1, 0].set_title("What explains SE / BSD contrast?", fontsize=9)
rv = [r_ for r_ in rois if "afm_relief_z" in r_ and r_.get("afm_relief_z") is not None]
ax[1, 1].scatter([abs(r_["afm_relief_z"]) for r_ in rv], [abs(r_["eds_chem_z"]) if r_.get("eds_chem_z") is not None else 0.3 for r_ in rv],
                 c=["C3" if "relief" in r_["full_verdict"] else "C0" for r_ in rv])
for r_ in rv:
    ax[1, 1].annotate(r_["roi"], (abs(r_["afm_relief_z"]), abs(r_["eds_chem_z"]) if r_.get("eds_chem_z") is not None else 0.3), fontsize=7)
ax[1, 1].axvline(3, ls=":", c="k"); ax[1, 1].axhline(3, ls=":", c="k"); ax[1, 1].set_xscale("symlog"); ax[1, 1].set_yscale("symlog")
ax[1, 1].set_xlabel("|AFM relief z| (permutation-calibrated)"); ax[1, 1].set_ylabel("|EDS chemistry z| (0.3 = below EDS sampling)")
ax[1, 1].set_title("ROI evidence plane", fontsize=9)
txt = "\n".join(f"{r_['roi'][:22]:22s} | survey: {r_['survey_verdict'][:26]:26s} | full: {r_['full_verdict'][:30]}" for r_ in rois)
ax[1, 2].text(0, 1, txt, family="monospace", fontsize=6.5, va="top"); ax[1, 2].axis("off")
ax[1, 2].set_title("ROI verdicts (survey-only vs full evidence)", fontsize=9)
save(fig, OUT / "04_task1_contrast.png")

# =========================================================== 8. one ROI end to end (the inclusion/pit)
# survey -> predicted relief (BSD only) -> AFM check -> EDS interpretation -> next measurement
roi_inc = next((r_ for r_ in rois if r_["roi"] == "inclusion"), None)
if props_i and roi_inc is not None:
    r0, c0 = big.centroid
    hw = int(round(0.75 * big.major_axis_length))
    sl = (slice(max(int(r0) - hw, 0), min(int(r0) + hw, SH[0])), slice(max(int(c0) - hw, 0), min(int(c0) + hw, SH[1])))
    th = big.orientation
    L = big.major_axis_length * 0.9
    tt = np.linspace(-L, L, 300)
    rr_, cc_ = r0 - np.cos(th) * tt, c0 - np.sin(th) * tt
    okp = ndi.map_coordinates(in_afm.astype(float), [rr_, cc_], order=0) > 0.5

    def prof(img):
        return ndi.map_coordinates(np.nan_to_num(img), [rr_, cc_], order=1)

    # survey-only prediction: uncalibrated PCA height, level and scale set from the survey alone (nm via unit slope gain
    # is unknown, so it is shown normalised); calibrated prediction: slope model trained on the OTHER checkerboard fold
    hs_loc = h_survey - np.nanmedian(h_survey[sl])
    ring_i = ndi.binary_dilation(incl_sem, iterations=30) & ~ndi.binary_dilation(incl_sem, iterations=10) & in_afm
    depth_afm = float((np.nanpercentile(H[incl_sem & in_afm], 1) - np.nanmedian(H[ring_i])) * 1000)
    depth_bsd = float((np.nanpercentile(fc_[incl_sem & in_afm], 1) - np.nanmedian(fc_[ring_i])) * 1000)
    SUMMARY["roi_walkthrough_inclusion"] = {"afm_mean_dH_nm": roi_inc["afm_dH_nm"], "afm_depth_p1_nm": depth_afm,
                                            "bsd_calibrated_depth_p1_nm": depth_bsd,
                                            "depth_rule": "1st percentile inside the object minus median of a 10-30 px ring"}
    fig = plt.figure(figsize=(20, 8.5))
    gsw = fig.add_gridspec(2, 5, height_ratios=[1, 0.8])
    a1 = fig.add_subplot(gsw[0, 0]); show(a1, d["se"][sl], "1  Survey: SE")
    a1.contour(incl_sem[sl], [0.5], colors="r", linewidths=1)
    a2 = fig.add_subplot(gsw[0, 1]); show(a2, S[sl], "1  Survey: BSD sum (dark compact object)")
    a2.plot(cc_ - sl[1].start, rr_ - sl[0].start, "y-", lw=0.8)
    a3 = fig.add_subplot(gsw[0, 2]); show(a3, hs_loc[sl], "2  Predicted relief from BSD only\n(uncalibrated, relative units)", cmap="cividis")
    a4 = fig.add_subplot(gsw[0, 3]); show(a4, np.where(in_afm, H, np.nan)[sl] * 1000, "3  AFM check (registered), nm", cmap="cividis", cbar=True)
    a5 = fig.add_subplot(gsw[0, 4]); show(a5, np.where(vb, fcu_sem_raw * 100, np.nan)[sl], "4  EDS Cu wt% (0.44 µm px; field-wide shift,\nnot the pit-free one of Sect. 4b)", cmap="viridis", cbar=True)
    a5.contour(incl_sem[sl], [0.5], colors="r", linewidths=1)
    b1 = fig.add_subplot(gsw[1, 0:2])
    pa = prof(H) * 1000
    pc_ = prof(fc_) * 1000
    ps_ = prof(hs_loc)
    ps_ = (ps_ - ps_[okp].mean()) / (ps_[okp].std() + 1e-12) * pa[okp].std() + pa[okp].mean()
    b1.plot(tt[okp] * p, pa[okp], "k-", label="AFM")
    b1.plot(tt[okp] * p, pc_[okp], "C0-", label="BSD calibrated (slope model + levelling from training blocks)")
    b1.plot(tt[okp] * p, ps_[okp], "C1--", label="BSD survey-only (shape; amplitude matched for display)")
    b1.set_xlabel("distance along the object axis (µm)"); b1.set_ylabel("height (nm)"); b1.legend(fontsize=7)
    b1.set_title(f"2-3  Prediction vs AFM along the object axis: deepest point AFM {depth_afm:+.0f} nm, "
                 f"BSD-calibrated {depth_bsd:+.0f} nm", fontsize=9)
    b2 = fig.add_subplot(gsw[1, 2])
    Ek = E / 1000
    b2.semilogy(Ek, spec_ring * kscale + 1, label="ring (scaled)")
    b2.semilogy(Ek, spec_in + 1, label="object")
    b2.set_xlim(0.2, 10); b2.set_xlabel("keV"); b2.legend(fontsize=7)
    incl_eds_info = SUMMARY["eds"]["inclusion_roi"]
    _pj = OUT.parent / "brass_pit" / "pit_chemistry.json"     # native-pixel analysis (run_brass_pit.py), if it has been run
    PIT = json.loads(_pj.read_text(encoding="utf-8")) if _pj.exists() else None
    if PIT:
        _pt = PIT["placebo_tests"]
        b2.set_title(f"4  EDS vs 946 placebos: L/K x{np.exp(_pt['log_ratio:L/K']['real']):.2f},\n"
                     f"Cu Ka/Zn Ka x{np.exp(_pt['log_ratio:CuKa/ZnKa']['real']):.2f}, O Ka x{np.exp(_pt['log_ratio:O Ka peak/local continuum']['real']):.2f}"
                     " (spectra shown: sums)", fontsize=8)
    else:
        b2.set_title("4  EDS spectra, object vs ring (display only; see run_brass_pit.py)", fontsize=9)
    b3 = fig.add_subplot(gsw[1, 3:5]); b3.axis("off")
    story = [
        "1  Survey (SE + 4Q-BSD, seconds): one large dark compact object; survey relief z = %.0f, BSD contrast is" % roi_inc["survey_relief_z"],
        "   slope/edge-dominated, so the survey alone cannot say whether it is a new phase or a hole.",
        "2  Predicted relief from BSD: a pit. Uncalibrated (no AFM) gives the shape; the AFM-calibrated BSD model",
        "   (one 3x2 detector-response matrix for the whole field) predicts a depth of %+.0f nm." % depth_bsd,
        "3  AFM check: pit confirmed, depth %+.0f nm; BSD under-estimates it by %.0f%% (steep walls compress BSD slopes)." % (
            depth_afm, 100 * (1 - depth_bsd / depth_afm)),
        "4  EDS interpretation (native pixels, run_brass_pit.py): soft lines/continuum lost to exit-path absorption;",
        "   footprint Cu %s above its beta-rich surroundings = alpha composition (pit lies on an alpha/beta" % (
            f"+{PIT['cu_decision_primary']['estimate_wt']:.1f} wt%" if PIT else "higher"),
        "   boundary: alpha grain vs Zn depletion undecided); O enriched (thin film); no foreign element.",
        "5  Next measurement: EBSD phase map of the pit (alpha FCC vs beta BCC) + EDS line at 3/5/7 kV for the film.",
    ]
    b3.text(0, 1, "\n".join(story), va="top", fontsize=8.5, family="monospace")
    fig.suptitle("Brass, one ROI end to end: survey -> predicted relief -> AFM check -> EDS interpretation -> next measurement", fontsize=11)
    save(fig, OUT / "00_roi_walkthrough.png")

dump_json(SUMMARY, OUT / "summary.json")
log("ALL DONE")
