"""PS/LDPE polymer: transfer of the workflow to weak chemistry + mechanics.

python run_polymer.py   -> results/polymer/*.png, summary.json
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology

sys.path.insert(0, str(Path(__file__).parent))
from fsw import afm, bsd, eds, features, io, planner, registration as R, stats, workflow  # noqa: E402
from fsw.plotting import dump_json, plt, save, scalebar, show  # noqa: E402

OUT = Path(__file__).parent / "results" / "polymer"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
SUMMARY: dict = {}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


d = io.load_polymer()
F = d["fine"]
sf, af, ff, ef = F["sem_frame"], F["afm_frame"], F["fire_frame"], F["eds_frame"]
SH = sf.shape
p = sf.px
dec = bsd.decompose(F["bsd"])
S = dec["S"]
vb = dec["valid"]
log("loaded fine field; SEM px", round(p, 4), "AFM px", round(af.px, 4))

# ================================================= 1. registration (AFM, FIRE -> SEM/BSD)
scale = (sf.px / af.px, sf.py / af.py)
fixS = np.where(vb, S, np.nanmedian(S))
hsaved = np.where(vb, F["bsd_height_saved"], np.nanmedian(F["bsd_height_saved"][vb]))
stiff_t = np.log(F["fire_stiffness_trace"])
stiff_r = np.log(F["fire_stiffness_retrace"])
afm_t = afm.line_level(F["afm_trace"])
afm_r = afm.line_level(F["afm_retrace"])
reg_fire = R.register(R.highpass(fixS, 6), vb, R.highpass(stiff_t, 3), scale, moving_px_um=(ff.px, ff.py),
                      tile=120, step=60, search=30, min_ncc=0.1)
reg_afm = R.register(R.highpass(hsaved, 6), vb, R.highpass(afm_t, 3), scale, moving_px_um=(af.px, af.py),
                     tile=120, step=60, search=30, min_ncc=0.1)


def nominal(fr):
    def fn(c, r):
        x, y = sf.to_world(c, r)
        return fr.to_pix(x, y)
    return fn


tab = {}
for nm, rg, fr in [("FIRE", reg_fire, ff), ("AFM", reg_afm, af)]:
    t = {"stage_coordinates_nominal": R.eval_transform_on_cp(rg.control_points, nominal(fr), (fr.px, fr.py))}
    for k, v in rg.loo.items():
        t[f"ours_{k}_independent_holdout"] = v
    t["internal_loo_residual (overlapping tiles; consistency only)"] = rg.loo_internal
    t["n_control_points"] = len(rg.control_points)
    t["notes"] = rg.notes
    tab[nm] = t
    log("registration", nm, {k: (round(v["median_um"], 3) if isinstance(v, dict) and "median_um" in v else "-") for k, v in t.items() if k != "notes"})
# consistency AFM vs FIRE registration (same nominal region)
rr, cc = np.mgrid[0:SH[0]:40, 0:SH[1]:40]
a1 = np.array(reg_afm.model(cc.ravel(), rr.ravel())) * af.px
a2 = np.array(reg_fire.model(cc.ravel(), rr.ravel())) * ff.px
ins = (a1[0] > 0) & (a1[0] < af.width) & (a1[1] > 0) & (a1[1] < af.height)
tab["AFM_vs_FIRE_independent_models_um"] = float(np.median(np.hypot(*(a1 - a2)[:, ins])))
# independent landmarks: extrema detected separately in BSD-height and AFM, never used by the fit
fl = R.feature_landmark_check(R.highpass(hsaved, 6), ndi.binary_erosion(vb, iterations=20), R.highpass(afm_t, 3),
                              reg_afm.model, (af.px, af.py))
tab["AFM"]["ours_quadratic_feature_landmarks"] = {k: fl[k] for k in ("median_um", "p90_um", "n")}
SUMMARY["registration"] = tab

reg_fire_r = R.register(R.highpass(fixS, 6), vb, R.highpass(stiff_r, 3), scale, moving_px_um=(ff.px, ff.py),
                        tile=120, step=60, search=30, min_ncc=0.1)
STF = R.warp_to_fixed(stiff_t, reg_fire.model, SH)
STF_r = R.warp_to_fixed(stiff_r, reg_fire_r.model, SH)
ADH = R.warp_to_fixed(F["fire_adhesion_trace"], reg_fire.model, SH)
FT = R.warp_to_fixed(afm.line_level(F["fire_topo_trace"]), reg_fire.model, SH)
H = R.warp_to_fixed(afm_t, reg_afm.model, SH)
reg_afm_r = R.register(R.highpass(hsaved, 6), vb, R.highpass(afm_r, 3), scale, moving_px_um=(af.px, af.py),
                       tile=120, step=60, search=30, min_ncc=0.1)
Hr = R.warp_to_fixed(afm_r, reg_afm_r.model, SH)
in_fire = np.isfinite(STF)
in_afm = np.isfinite(H)

# ================================================= 2. survey segmentation of domains (BSD only)
Ssm = ndi.gaussian_filter(fixS, 1.5)
bg = ndi.gaussian_filter(fixS, 40)
Z = features.robust_z(Ssm - bg, vb)
thr_dark = -filters.threshold_otsu(np.clip(-Z[vb], 0, None))
dark = (Z < min(thr_dark, -2.0)) & vb
dark = morphology.remove_small_objects(ndi.binary_opening(dark, iterations=1), 25)
bright = (Z > 4.0) & vb
bright = morphology.remove_small_objects(bright, 10)
lab_dark = measure.label(dark)
lab_bright = measure.label(bright)
props_dark = measure.regionprops(lab_dark)
props_bright = measure.regionprops(lab_bright)
# reference: soft regions from FIRE stiffness (independent instrument)
st_sm = ndi.gaussian_filter(np.nan_to_num(STF, nan=np.nanmedian(STF)), 1.0)
fire_valid = ndi.binary_erosion(in_fire, iterations=5)
thr_soft = filters.threshold_otsu(st_sm[fire_valid])
soft = (st_sm < thr_soft) & fire_valid
soft = morphology.remove_small_objects(soft, 25)
ov = fire_valid & vb
seg = {"pixel_dice_dark_vs_soft": workflow.dice(dark & ov, soft & ov), "pixel_iou": workflow.iou(dark & ov, soft & ov)}
lab_soft = measure.label(soft & ov)
om = {f"iou>={t_}": workflow.object_match(measure.label(dark & ov), lab_soft, t_) for t_ in (0.3, 0.5)}
seg.update({"object_match_one_to_one": om,
            "object_rule": "Hungarian one-to-one matching on IoU; each FIRE domain can be credited once",
            "n_survey_domains_in_fire": om["iou>=0.3"]["n_pred"], "n_fire_soft_domains": om["iou>=0.3"]["n_ref"],
            "stiffness_threshold_log": float(thr_soft)})
# bright BSD spots: what are they?  stiffness/height inside vs ring
bright_ev = []
for q_ in props_bright:
    m_ = lab_bright == q_.label
    if not (in_fire[m_].all() and in_afm[m_].all()):
        continue
    ring = stats.ring_of(m_, 3, 10, vb)
    bright_ev.append({"dH_nm": float((np.nanmean(H[m_]) - np.nanmean(H[ring])) * 1000),
                      "dlogStiff": float(np.nanmean(STF[m_]) - np.nanmean(STF[ring])),
                      "area_um2": float(m_.sum() * p * p)})
seg["bright_spots"] = {"n_total": len(props_bright), "n_in_afm_fire": len(bright_ev),
                       "median_dH_nm": float(np.median([b["dH_nm"] for b in bright_ev])) if bright_ev else None,
                       "median_dlogStiffness": float(np.median([b["dlogStiff"] for b in bright_ev])) if bright_ev else None}
SUMMARY["segmentation"] = seg
log("segmentation", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in seg.items() if k != "bright_spots"}, seg["bright_spots"])

# ================================================= 3. per-domain mechanics + relief (trace and retrace)
dom = []
for q_ in props_dark:
    m_ = lab_dark == q_.label
    if not (in_fire[m_].mean() > 0.95 and in_afm[m_].mean() > 0.95) or m_.sum() < 40:
        continue
    ring = stats.ring_of(m_, 4, 12, vb & in_fire & in_afm)
    if ring.sum() < 50:
        continue
    r0_, c0_ = q_.centroid
    x_, y_ = sf.to_world(c0_, r0_)
    dom.append({"x_um": float(x_), "y_um": float(y_), "eq_diam_um": float(q_.equivalent_diameter_area * p),
                "bsd_z": float(np.mean(Z[m_])),
                "stiff_ratio_trace": float(np.exp(np.nanmedian(STF[m_]) - np.nanmedian(STF[ring]))),
                "stiff_ratio_retrace": float(np.exp(np.nanmedian(STF_r[m_]) - np.nanmedian(STF_r[ring]))),
                "adh_ratio": float(np.nanmedian(ADH[m_]) / np.nanmedian(ADH[ring])),
                "dH_nm_trace": float((np.nanmedian(H[m_]) - np.nanmedian(H[ring])) * 1000),
                "dH_nm_retrace": float((np.nanmedian(Hr[m_]) - np.nanmedian(Hr[ring])) * 1000),
                "dH_fire_topo_nm": float((np.nanmedian(FT[m_]) - np.nanmedian(FT[ring])) * 1000),
                "label": int(q_.label)})
st_t = np.array([x["stiff_ratio_trace"] for x in dom])
st_r = np.array([x["stiff_ratio_retrace"] for x in dom])
dh_t = np.array([x["dH_nm_trace"] for x in dom])
dh_r = np.array([x["dH_nm_retrace"] for x in dom])
dh_f = np.array([x["dH_fire_topo_nm"] for x in dom])
SUMMARY["domains"] = {
    "n_domains_measured": len(dom),
    "stiffness_ratio_domain_over_matrix_median": float(np.median(st_t)),
    "stiffness_ratio_IQR": [float(np.percentile(st_t, 25)), float(np.percentile(st_t, 75))],
    "fraction_softer_than_matrix": float(np.mean(st_t < 1)),
    "adhesion_ratio_median": float(np.median([x["adh_ratio"] for x in dom])),
    "relief_dH_nm_median": float(np.median(dh_t)), "relief_dH_IQR": [float(np.percentile(dh_t, 25)), float(np.percentile(dh_t, 75))],
    "trace_retrace_r_stiffness_ratio": float(np.ma.corrcoef(np.ma.masked_invalid(np.log(st_t)), np.ma.masked_invalid(np.log(st_r)))[0, 1]),
    "trace_retrace_r_relief": float(np.ma.corrcoef(np.ma.masked_invalid(dh_t), np.ma.masked_invalid(dh_r))[0, 1]),
    "afm_vs_fire_topography_r_relief": float(np.corrcoef(dh_t, dh_f)[0, 1]),
    "relief_vs_stiffness_spearman": float(np.corrcoef(np.argsort(np.argsort(dh_t)), np.argsort(np.argsort(st_t)))[0, 1]),
    "size_vs_relief_spearman": float(np.corrcoef(np.argsort(np.argsort([x["eq_diam_um"] for x in dom])), np.argsort(np.argsort(dh_t)))[0, 1]),
}
log("domains", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in SUMMARY["domains"].items()})

# ================================================= 4. EDS: is there chemical contrast?
cube = np.asarray(F["eds_cube"], float)
E = F["eds_energy"]
tot = cube.sum(-1)
cum = cube.sum((0, 1))
from scipy.signal import find_peaks  # noqa: E402
pk, _ = find_peaks(cum, prominence=cum.max() * 0.002)
peaks_keV = [round(E[i] / 1000, 3) for i in pk if E[i] < 12000]
ident = []
for e_ in peaks_keV:
    best = min(eds.LINES, key=lambda l: abs(eds.LINES[l] - e_))
    ident.append((e_, best if abs(eds.LINES[best] - e_) < 0.06 else "?"))
# EDS grid -> SEM: shared beam coordinates (nominal); check by correlating EDS totals with BSD
er, ec = np.mgrid[0:ef.shape[0], 0:ef.shape[1]]
lines_poly = ["C Ka", "O Ka", "Si Ka", "N Ka"]
net = {l: eds.window_net(cube, E, l)[0] for l in lines_poly}
# map domains (survey) onto EDS grid by nominal coordinates
rr_, cc_ = np.mgrid[0:SH[0], 0:SH[1]]
wx_, wy_ = sf.to_world(cc_, rr_)
ecol, erow = ef.to_pix(wx_, wy_)
ecol = np.clip(np.round(ecol).astype(int), 0, ef.shape[1] - 1)
erow = np.clip(np.round(erow).astype(int), 0, ef.shape[0] - 1)
eidx = erow * ef.shape[1] + ecol
NE_ = ef.shape[0] * ef.shape[1]
frac_dark = (np.bincount(eidx.ravel(), weights=dark.ravel().astype(float), minlength=NE_) /
             np.bincount(eidx.ravel(), minlength=NE_)).reshape(ef.shape)
Sbar = (np.bincount(eidx.ravel(), weights=fixS.ravel(), minlength=NE_) / np.bincount(eidx.ravel(), minlength=NE_)).reshape(ef.shape)
reg_chk = {"corr_total_counts_vs_BSD": float(np.corrcoef(tot.ravel(), Sbar.ravel())[0, 1]),
           "corr_C_vs_domain_fraction": float(np.corrcoef(net["C Ka"].ravel(), frac_dark.ravel())[0, 1]),
           "corr_Si_vs_domain_fraction": float(np.corrcoef(net["Si Ka"].ravel(), frac_dark.ravel())[0, 1])}
dom_e = frac_dark > 0.6
mat_e = frac_dark < 0.02
spec_d, spec_m = cube[dom_e].sum(0), cube[mat_e].sum(0)
si_net = eds.window_net(cube, E, "Si Ka")[0]
soft = cube[..., (E > 200) & (E < 600)].sum(-1)  # C/N/O region incl. continuum
frac_si = float(eds.window_net(cum, E, "Si Ka")[0] / cum.sum())
tests = {}
rng = np.random.default_rng(0)
idd, idm = np.flatnonzero(dom_e.ravel()), np.flatnonzero(mat_e.ravel())
for nm_, mp in [("Si_Ka_net_per_pixel", si_net), ("soft_xray_0.2-0.6keV_per_pixel", soft), ("total_counts", tot)]:
    v = mp.ravel()
    obs = v[idd].mean() / v[idm].mean() - 1
    bs = [v[rng.choice(idd, len(idd))].mean() / v[rng.choice(idm, len(idm))].mean() - 1 for _ in range(500)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    tests[nm_] = {"domain_over_matrix_minus_1": float(obs), "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}
# bright BSD spots: Si excess? (film holes exposing substrate would raise Si)
frac_bright = (np.bincount(eidx.ravel(), weights=bright.ravel().astype(float), minlength=NE_) /
               np.bincount(eidx.ravel(), minlength=NE_)).reshape(ef.shape)
ib = np.flatnonzero((frac_bright > 0.15).ravel())
if len(ib) > 5:
    v = si_net.ravel()
    obs = v[ib].mean() / v[idm].mean() - 1
    bs = [v[rng.choice(ib, len(ib))].mean() / v[rng.choice(idm, len(idm))].mean() - 1 for _ in range(500)]
    tests["Si_Ka_at_bright_spots_vs_matrix"] = {"rel_diff": float(obs), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                               "n_eds_px": int(len(ib))}
R_poly15 = eds.kanaya_okayama_range_um(15, 12.0, 6.0, 1.0)
R_poly5 = eds.kanaya_okayama_range_um(5, 12.0, 6.0, 1.0)
SUMMARY["eds"] = {"peaks_in_cumulative_spectrum_keV": ident, "Si_Ka_fraction_of_all_counts": frac_si,
                  "net_counts_cumulative": {l: float(eds.window_net(cum, E, l)[0]) for l in lines_poly},
                  "registration_check": reg_chk,
                  "n_domain_pixels": int(dom_e.sum()), "n_matrix_pixels": int(mat_e.sum()),
                  "domain_vs_matrix_tests": tests,
                  "electron_range_um_hydrocarbon": {"15kV": R_poly15, "5kV": R_poly5},
                  "physics_note": "Spectrum is dominated by the Si substrate (incl. a Si Ka pile-up sum peak at 3.48 keV); "
                                  "the C K line has no measurable net intensity. At 15 kV the electron range in a hydrocarbon "
                                  f"(~{R_poly15:.1f} µm, Kanaya-Okayama) far exceeds the film, so X-rays come mostly from Si. "
                                  "PS (C8H8)n and LDPE (CH2)n contain only C and H, so even a surface-sensitive low-kV spectrum "
                                  "would not label the phases; Si-signal differences track local film thickness/density.",
                  "verdict": "EDS chemistry UNRESOLVED as a PS/LDPE label source; used only as a thickness/substrate indicator"}
log("EDS", ident[:12], "Si frac", round(frac_si, 3), reg_chk, tests)

# ================================================= 5. Task 2 transfer: BSD 4Q height vs AFM
region = ndi.binary_erosion(in_afm & vb, iterations=10)
gb = workflow.geometry_benchmark(F["bsd"], np.where(in_afm, H, np.nan), p, region, saved_height=F["bsd_height_saved"])
table2, heights2, info2 = gb["table"], gb["heights"], gb["info"]
gxp, gyp = gb["pca_slopes"]
tr, te = gb["split0"]
nf = bsd.height_metrics(np.nan_to_num(Hr), np.nan_to_num(H), tr, te, 2, True)
nf2 = bsd.height_metrics(np.nan_to_num(FT), np.nan_to_num(H), tr & in_fire, te & in_fire, 2, True)
table2["AFM_retrace_vs_trace_(noise_floor)"] = {"height_r": nf["pearson_r"], "height_rmse_nm": nf["rmse_um"] * 1000,
                                               "reference_free_r": bsd.reference_free_r(Hr, H, region, te)}
table2["FIRE_topography_vs_AFM_(independent_scan)"] = {"height_r": nf2["pearson_r"], "height_rmse_nm": nf2["rmse_um"] * 1000}
SUMMARY["task2_geometry_table"] = table2
SUMMARY["task2_info"] = info2
for k, v in table2.items():
    log(f"  {k:42s} r={v['height_r']:.3f} free={v.get('reference_free_r')} half={v.get('half_field_r')} "
        f"rmse={v['height_rmse_nm']:.1f} nm")

# ================================================= 6. Task 1: what explains SE / BSD contrast?
ok = ndi.binary_erosion(in_afm & in_fire & vb, iterations=6)
sub = np.random.default_rng(0).choice(np.flatnonzero(ok.ravel()), 60000, replace=False)
blk = bsd.block_split(SH, ok, 4, 0)[0].ravel()[sub]
Hs = ndi.gaussian_filter(np.nan_to_num(H), 2)
gy_, gx_ = np.gradient(Hs, p)
geo = np.stack([np.hypot(gx_, gy_).ravel()[sub], ndi.laplace(Hs).ravel()[sub], (Hs - ndi.gaussian_filter(Hs, 30)).ravel()[sub],
                gx_.ravel()[sub], gy_.ravel()[sub]], 1)
mech = np.stack([ndi.gaussian_filter(np.nan_to_num(STF), 2).ravel()[sub], ndi.gaussian_filter(np.nan_to_num(ADH), 2).ravel()[sub]], 1)
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
t1 = {}
for yn, yimg in [("SE_7.5kV", F["se_7p5kV"]), ("SE_15kV", F["se_15kV"]), ("BSD_sum", fixS)]:
    yv = ndi.gaussian_filter(yimg, 2).ravel()[sub]
    t1[yn] = {}
    for fsn, X in [("geometry(AFM)", geo), ("mechanics(FIRE)", mech), ("geometry+mechanics", np.c_[geo, mech])]:
        r2 = []
        for fold in (0, 1):
            trm = blk if fold == 0 else ~blk
            mdl = RandomForestRegressor(200, min_samples_leaf=20, random_state=0, n_jobs=-1).fit(X[trm], yv[trm])
            r2.append(1 - np.mean((mdl.predict(X[~trm]) - yv[~trm]) ** 2) / np.var(yv[~trm]))
        t1[yn][fsn] = float(np.mean(r2))
    log("  task1", yn, {k: round(v, 3) for k, v in t1[yn].items()})
SUMMARY["task1_variance_explained_native_scale"] = {"note": "mechanics (FIRE) stands in for material identity; EDS too weak",
                                                    "results_r2": t1}
# domain contrast in each survey channel (effect size, domains vs matrix)
matrix_px = vb & ~ndi.binary_dilation(dark | bright, iterations=4)
eff = {}
for nm, img in [("SE_7.5kV", F["se_7p5kV"]), ("SE_15kV", F["se_15kV"]), ("BSD_sum", fixS), ("BSD_composition", F["bsd_composition"])]:
    a = ndi.gaussian_filter(np.nan_to_num(img, nan=np.nanmedian(img)), 1.5)
    eff[nm] = float((np.median(a[dark]) - np.median(a[matrix_px])) / (1.4826 * np.median(np.abs(a[matrix_px] - np.median(a[matrix_px])))))
SUMMARY["survey_domain_contrast_effect_size"] = eff
# material assignment with explicit evidence
zbar = {"PS": 0.923 * 6 + 0.077 * 1, "LDPE": 0.856 * 6 + 0.144 * 1}
SUMMARY["material_assignment"] = {
    "domains": "LDPE-like (provisional)", "matrix": "PS-like (provisional)",
    "evidence": [f"FIRE: domains {SUMMARY['domains']['fraction_softer_than_matrix'] * 100:.0f}% softer than matrix "
                 f"(median stiffness ratio {SUMMARY['domains']['stiffness_ratio_domain_over_matrix_median']:.2f}); "
                 "glassy PS (E~3 GPa) is stiffer than LDPE (E~0.2 GPa)",
                 f"BSD: domains darker (effect size {eff['BSD_sum']:.1f} MAD); mass-weighted mean Z PS {zbar['PS']:.2f} > LDPE {zbar['LDPE']:.2f}, "
                 "and PS is denser (1.05 vs 0.92 g/cm3)",
                 "EDS: no usable discriminator (both pure hydrocarbons)"],
    "confidence": "medium: two independent physical signals agree, but FIRE is uncalibrated (relative only) and the BSD "
                  "contrast could include thickness/charging effects",
    "would_confirm": "calibrated nano-mechanics (known-modulus reference) or Raman/IR on 2-3 domains",
}

# ================================================= 7. Task 3: query on polymer
QUERY = "Find soft domains with notable surface relief and recommend where to measure stiffness"
qp = planner.parse_query(QUERY)
cand = []
hsurvey = heights2["pca_curl_uncalibrated"]
hsurvey = hsurvey - ndi.gaussian_filter(hsurvey, 60)
for q_ in props_dark:
    m_ = lab_dark == q_.label
    if m_.sum() < 40 or not (in_fire[m_].mean() > 0.95 and in_afm[m_].mean() > 0.95):
        continue
    ring = stats.ring_of(m_, 4, 12, vb & in_fire & in_afm)
    if ring.sum() < 50:
        continue
    r0_, c0_ = q_.centroid
    x_, y_ = sf.to_world(c0_, r0_)
    st = np.exp(np.nanmedian(STF[m_]) - np.nanmedian(STF[ring]))
    rel = abs(np.nanmedian(H[m_]) - np.nanmedian(H[ring])) * 1000
    sv = [np.mean(Z[m_]), abs(np.mean(hsurvey[m_]) - np.mean(hsurvey[ring])), q_.equivalent_diameter_area * p,
          np.std(F["se_7p5kV"][m_]), np.mean(F["se_7p5kV"][m_]) - np.mean(F["se_7p5kV"][ring])]
    cand.append((x_, y_, st, rel, *sv))
cand = np.array(cand)
soft_thr = 0.7  # a priori: domain at least 30% softer than its surroundings
cost_fire = 128 / 0.25 + 60  # 2 µm FIRE window, 128 lines at 0.25 Hz (metadata) + 60 s overhead (assumption)
relief_noise = float(np.nanstd(dh_t - dh_r) / np.sqrt(2))
rk = lambda v: np.argsort(np.argsort(v)) / max(len(v) - 1, 1)  # noqa: E731
budgets = np.arange(0, 4801, 240.0)


def task3_fold(cal, ev):
    """Relief threshold from `cal` domains only; replay all policies on `ev` domains."""
    rel_thr = float(max(np.percentile(cand[cal, 3], 60), 3 * relief_noise))
    cs_ = planner.CandidateSet(xy_um=cand[ev, :2], size_um=2.0, survey=cand[ev, 4:],
                               survey_names=["bsd_z", "bsd_height_contrast", "diameter_um", "se_std", "se_contrast"],
                               hidden={"soft": cand[ev, 2], "relief": cand[ev, 3]},
                               hidden_noise={"soft": 0.05, "relief": relief_noise},
                               cost_s={"soft": cost_fire, "relief": 1.0},  # relief comes with the same FIRE scan
                               thresholds={"soft": ("low", soft_thr), "relief": ("high", rel_thr)},
                               se_contrast=np.abs(cand[ev, 8]))
    pri = {"soft": 0.1 + 0.8 * rk(-cs_.survey[:, 0]), "relief": 0.1 + 0.8 * rk(cs_.survey[:, 1])}
    cmp_f = planner.compare_policies(cs_, budgets, priors=pri, n_seeds=20)
    return cs_, cmp_f, {"n_calibration": int(len(cal)), "n_evaluation": int(len(ev)), "relief_threshold_nm": rel_thr,
                        "n_targets": int(sum(cs_.is_target(i) for i in range(cs_.n)))}


folds, x_split = planner.calibration_folds(cand[:, :2], 2.0, axis=0)
F3 = [task3_fold(c_, e_) for c_, e_ in folds]
cmp_ = planner.merge_folds([f_[1] for f_ in F3])
cs = F3[0][0]
n_targets = int(sum(f_[2]["n_targets"] for f_ in F3))
SUMMARY["task3"] = {"query": QUERY, "parsed": qp, "n_candidates": int(len(cand)), "n_true_targets_scored": n_targets,
                    "design": f"two-fold cross-fitting at x = {x_split:.1f} µm (thresholds from one half, replay on the "
                              "other, roles swapped); 20 paired noise seeds per fold",
                    "folds": [f_[2] for f_ in F3],
                    "target_definition": f"FIRE stiffness ratio < {soft_thr} (a priori) and |AFM relief| >= the 60th "
                                         "percentile of the calibration half (and >= 3x trace/retrace noise)",
                    "cost_s_per_FIRE_window": cost_fire,
                    "policy_comparison": planner.summarise(cmp_, budgets, n_targets)}
log("task3", n_targets, "targets", {k: (round(v["auc_norm_mean"], 2), v.get("paired_auc_diff_vs_bayes"))
                                     for k, v in SUMMARY["task3"]["policy_comparison"].items() if isinstance(v, dict)})
run = cmp_["bayes"]["runs"][0]
recs = [{"rank": i + 1, "x_um": float(cs.xy_um[j, 0]), "y_um": float(cs.xy_um[j, 1]),
         "stiffness_ratio": float(cs.hidden["soft"][j]), "relief_nm": float(cs.hidden["relief"][j]),
         "true_target": cs.is_target(j),
         "recommendation": "FIRE map 2x2 µm, 128 lines @0.25 Hz; report domain/matrix stiffness ratio (relative, uncalibrated)"}
        for i, j in enumerate(run["confirmed"])]
SUMMARY["task3_recommendations"] = recs

# ================================================= 8. broad area (separate field)
B = d["broad"]
bsf, baf = B["sem_frame"], B["afm_frame"]
decb = bsd.decompose(B["bsd"])
Sb = np.where(decb["valid"], decb["S"], np.nanmedian(decb["S"]))
scb = (bsf.px / baf.px, bsf.py / baf.py)
reg_b = R.register(R.highpass(Sb, 8), decb["valid"], R.highpass(np.log(B["fire_stiffness_trace"]), 4), scb,
                   moving_px_um=(baf.px, baf.py), tile=120, step=60, search=40, min_ncc=0.1)
reg_ba = R.register(R.highpass(np.where(decb["valid"], B["bsd_height_saved"], 0), 8), decb["valid"],
                    R.highpass(afm.line_level(B["afm_trace"]), 4), scb, moving_px_um=(baf.px, baf.py),
                    tile=120, step=60, search=40, min_ncc=0.1)
broad = {}
for nm, rg in [("FIRE_stiffness", reg_b), ("AFM_topography", reg_ba)]:
    broad[nm] = {"stage_nominal": R.eval_transform_on_cp(rg.control_points, (lambda c, r: baf.to_pix(*bsf.to_world(c, r))), (baf.px, baf.py)) if len(rg.control_points) else None,
                 "loo": rg.loo, "n_cp": len(rg.control_points), "notes": rg.notes}
SBH = bsf.shape
STb = R.warp_to_fixed(np.log(B["fire_stiffness_trace"]), reg_b.model, SBH)
ADb = R.warp_to_fixed(B["fire_adhesion_trace"], reg_b.model, SBH)
Hb = R.warp_to_fixed(afm.plane_level(B["afm_trace"]), reg_ba.model, SBH)
# two-region segmentation from survey (BSD sum, heavily smoothed)
Sbs = ndi.gaussian_filter(Sb, 6)
thr_b = filters.threshold_otsu(Sbs[decb["valid"]])
reg_dark = (Sbs < thr_b) & decb["valid"]
ovb = np.isfinite(STb) & decb["valid"]
broad["region_dark_fraction"] = float(reg_dark.mean())
if ovb.sum() > 1000 and (reg_dark & ovb).sum() > 500 and (~reg_dark & ovb).sum() > 500:
    broad["dark_minus_bright"] = {
        "log_stiffness": float(np.nanmedian(STb[reg_dark & ovb]) - np.nanmedian(STb[~reg_dark & ovb])),
        "adhesion_ratio": float(np.nanmedian(ADb[reg_dark & ovb]) / np.nanmedian(ADb[~reg_dark & ovb])),
        "height_nm": float((np.nanmedian(Hb[reg_dark & ovb]) - np.nanmedian(Hb[~reg_dark & ovb])) * 1000)}
    regb = ndi.binary_erosion(np.isfinite(Hb) & decb["valid"], iterations=10)
    gbb = workflow.geometry_benchmark(B["bsd"], Hb, bsf.px, regb, saved_height=B["bsd_height_saved"])
    broad["task2_geometry_table"] = gbb["table"]
    # new-field tests: slope models calibrated elsewhere, applied here with NO refit
    nft = {"polymer_fine_field_model_on_broad_field": workflow.transfer_calibration(
        info2["full_field_slope_model"], B["bsd"], Hb, bsf.px, regb)}
    bm = OUT.parent / "brass" / "bsd_slope_model.json"
    if bm.exists():
        import json
        nft["brass_model_on_polymer_broad_field (cross-sample)"] = workflow.transfer_calibration(
            json.loads(bm.read_text(encoding="utf-8")), B["bsd"], Hb, bsf.px, regb)
    nft["same_field_calibrated_half_field_r (for comparison)"] = gbb["table"]["afm_calibrated_ABR"]["half_field_r"]
    broad["task2_new_field_tests"] = nft
    log("new-field tests", nft)
SUMMARY["broad_area"] = broad
log("broad", {k: v for k, v in broad.items() if k not in ("task2_geometry_table", "FIRE_stiffness", "AFM_topography")})
if "task2_geometry_table" in broad:
    for k, v in broad["task2_geometry_table"].items():
        log(f"   broad {k:30s} r={v['height_r']:.3f}")

# ================================================= figures
fig, ax = plt.subplots(2, 4, figsize=(20, 10))
show(ax[0, 0], F["se_7p5kV"], "SE 7.5 kV (survey)")
scalebar(ax[0, 0], p, 5, shape=SH)
show(ax[0, 1], fixS, "BSD sum + survey domains (red) / bright spots (cyan)")
ax[0, 1].contour(dark, [0.5], colors="r", linewidths=0.5)
ax[0, 1].contour(bright, [0.5], colors="c", linewidths=0.5)
ax[0, 1].contour(in_fire, [0.5], colors="y", linewidths=1)
show(ax[0, 2], np.where(in_fire, np.exp(STF), np.nan), "FIRE stiffness (registered), nN/µm (uncalibrated)", cmap="magma", cbar=True)
ax[0, 2].contour(dark & in_fire, [0.5], colors="c", linewidths=0.4)
show(ax[0, 3], np.where(in_afm, H * 1000, np.nan), "AFM topography (registered, line-levelled), nm", cmap="cividis", cbar=True)
ax[1, 0].scatter(st_t, dh_t, c=[x["eq_diam_um"] for x in dom], cmap="viridis", s=18)
ax[1, 0].axvline(1, color="k", ls=":"); ax[1, 0].axhline(0, color="k", ls=":")
ax[1, 0].set_xscale("log"); ax[1, 0].set_xlabel("domain/matrix stiffness ratio (FIRE)"); ax[1, 0].set_ylabel("domain relief vs ring (nm)")
ax[1, 0].set_title(f"{len(dom)} survey domains: mechanics vs relief (colour = diameter)", fontsize=9)
Ek = E / 1000
ax[1, 1].semilogy(Ek, spec_m / spec_m[(Ek > 0.2) & (Ek < 2)].sum() + 1e-9, label="matrix pixels")
ax[1, 1].semilogy(Ek, spec_d / spec_d[(Ek > 0.2) & (Ek < 2)].sum() + 1e-9, label="domain pixels")
ax[1, 1].set_xlim(0.1, 4); ax[1, 1].legend(fontsize=8); ax[1, 1].set_xlabel("keV")
ax[1, 1].set_title("EDS: domain vs matrix spectra (normalised); Si substrate dominates", fontsize=9)
names = [n for n in table2 if not n.startswith(("AFM_", "FIRE_", "background"))]
xx = np.arange(len(names))
ax[1, 2].bar(xx - 0.27, [table2[n]["reference_free_r"] for n in names], 0.27, label="nothing fitted to AFM")
ax[1, 2].bar(xx, [table2[n]["height_r"] for n in names], 0.27, label="AFM-levelled, checkerboard")
ax[1, 2].bar(xx + 0.27, [table2[n]["half_field_reference_free_r"] for n in names], 0.27,
        label="new field: model from other half, nothing fitted here")
ax[1, 2].axhline(table2["background_only_quadratic"]["height_r"], color="C3", ls="--", label="quadratic background only")
ax[1, 2].axhline(table2["AFM_retrace_vs_trace_(noise_floor)"]["height_r"], color="k", ls=":", label="AFM trace vs retrace")
ax[1, 2].axhline(table2["FIRE_topography_vs_AFM_(independent_scan)"]["height_r"], color="r", ls=":", label="FIRE topo vs AFM")
ax[1, 2].set_xticks(range(len(names))); ax[1, 2].set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7)
ax[1, 2].set_ylabel("held-out r vs AFM"); ax[1, 2].legend(fontsize=6, loc="lower right"); ax[1, 2].set_title("BSD 4Q height vs AFM (polymer)", fontsize=9)
for pol, col in [("bayes", "C3"), ("se_only", "C1"), ("grid", "C2"), ("random", "C0")]:
    m_, s_ = np.array(cmp_[pol]["mean"]), np.array(cmp_[pol]["sd"])
    ax[1, 3].plot(budgets / 60, m_, color=col, label=pol)
    ax[1, 3].fill_between(budgets / 60, m_ - s_, m_ + s_, color=col, alpha=0.15)
ax[1, 3].set_xlabel("FIRE time budget (min)"); ax[1, 3].set_ylabel("confirmed targets")
ax[1, 3].set_title(f"Replay, 2 cross-fit folds x 20 paired seeds ({n_targets} targets)", fontsize=9); ax[1, 3].legend(fontsize=8)
save(fig, OUT / "polymer_overview.png")

fig, ax = plt.subplots(1, 4, figsize=(20, 5))
show(ax[0], Sb, "Broad area BSD sum: survey 2-region split")
ax[0].contour(reg_dark, [0.5], colors="r", linewidths=0.8)
ax[0].contour(np.isfinite(STb), [0.5], colors="y", linewidths=1)
show(ax[1], np.where(np.isfinite(STb), np.exp(STb), np.nan), "FIRE stiffness (registered)", cmap="magma", cbar=True)
ax[1].contour(reg_dark, [0.5], colors="c", linewidths=0.5)
show(ax[2], np.where(np.isfinite(ADb), ADb, np.nan), "FIRE adhesion (registered), nN", cmap="viridis", cbar=True)
show(ax[3], np.where(np.isfinite(Hb), Hb * 1000, np.nan), "AFM topography (registered), nm", cmap="cividis", cbar=True)
save(fig, OUT / "polymer_broad_area.png")
dump_json(SUMMARY, OUT / "summary.json")
log("ALL DONE")
