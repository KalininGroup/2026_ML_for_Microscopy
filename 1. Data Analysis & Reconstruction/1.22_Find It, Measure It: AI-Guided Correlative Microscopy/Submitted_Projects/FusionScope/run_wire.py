"""Nb3Sn superconducting wire: transfer of the workflow across scales (60 µm, 20 µm AFM, 700 µm overview).

python run_wire.py   -> results/wire/*.png, summary.json

The wire export has no BSD quadrants and no EDS spectrum cube, so Task 2 (BSD 4Q geometry) is not
applicable here; the element maps are min-max scaled per element ("a.u."), so only within-element
contrasts and spatial co-location are used, never cross-element concentration ratios.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from skimage import filters, measure, morphology

sys.path.insert(0, str(Path(__file__).parent))
from fsw import afm, bsd, eds, features, io, planner, registration as R, workflow  # noqa: E402
from fsw.plotting import dump_json, plt, save, scalebar, show  # noqa: E402

OUT = Path(__file__).parent / "results" / "wire"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
SUMMARY: dict = {}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def gmm_threshold(v, seed=0):
    """Two-class 1-D GMM decision point (between the two means)."""
    from sklearn.mixture import GaussianMixture
    v = v[np.isfinite(v)]
    sub = np.random.default_rng(seed).choice(v, min(len(v), 200000), replace=False)
    g = GaussianMixture(2, random_state=seed).fit(sub[:, None])
    lo, hi = np.sort(g.means_.ravel())
    xs = np.linspace(lo, hi, 2001)[:, None]
    pr = g.predict_proba(xs)
    k_hi = int(np.argmax(g.means_.ravel()))
    return float(xs[np.argmin(np.abs(pr[:, k_hi] - 0.5)), 0])


def block_boot_diff(img, ma, mb, valid, n_blocks=6, n_boot=400, seed=0):
    """Median(img|ma) - median(img|mb) with a spatial block bootstrap CI (blocks resampled)."""
    rng = np.random.default_rng(seed)
    H_, W_ = img.shape
    rr, cc = np.nonzero(valid)
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    eb = np.linspace(r0, r1, n_blocks + 1).astype(int)
    ec = np.linspace(c0, c1, n_blocks + 1).astype(int)
    blocks = []
    for i in range(n_blocks):
        for j in range(n_blocks):
            sl = (slice(eb[i], eb[i + 1]), slice(ec[j], ec[j + 1]))
            a = img[sl][ma[sl] & valid[sl]]
            b = img[sl][mb[sl] & valid[sl]]
            blocks.append((a[np.isfinite(a)], b[np.isfinite(b)]))
    obs = float(np.median(np.concatenate([x[0] for x in blocks])) - np.median(np.concatenate([x[1] for x in blocks])))
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(blocks), len(blocks))
        a = np.concatenate([blocks[i][0] for i in idx])
        b = np.concatenate([blocks[i][1] for i in idx])
        if len(a) > 10 and len(b) > 10:
            bs.append(np.median(a) - np.median(b))
    return obs, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def autocorr_pitch(img, mask, px_um, rmax_px):
    """Dominant repeat distance from the radially averaged autocorrelation (first peak after the central lobe)."""
    a = np.where(mask, img - img[mask].mean(), 0.0)
    f = np.fft.rfft2(a, s=(2 * a.shape[0], 2 * a.shape[1]))
    ac = np.fft.irfft2(np.abs(f) ** 2)[: rmax_px + 1, : rmax_px + 1]
    ac = ac / ac[0, 0]
    yy, xx = np.mgrid[0: rmax_px + 1, 0: rmax_px + 1]
    rad = np.hypot(yy, xx).astype(int)
    prof = ndi.mean(ac, rad, np.arange(rmax_px + 1))
    d1 = np.diff(prof)
    mins = np.flatnonzero((d1[:-1] < 0) & (d1[1:] >= 0))
    if not len(mins):
        return np.nan, prof
    m0 = mins[0] + 1
    pk = m0 + int(np.argmax(prof[m0:]))
    return float(pk * px_um), prof


d = io.load_wire()
SUMMARY["dataset_notes"] = [
    "no BSD quadrant data and no EDS spectrum cube in the wire export -> Task 2 (4Q geometry) not applicable",
    "EDS element maps are stored min-max scaled per element (stored_max=1): within-element contrasts and "
    "co-location are meaningful, cross-element concentration ratios are not",
    "accelerating voltage not given in the wire metadata -> interaction-volume statements use 15-20 kV as an assumption",
]

# =========================================================== 1. QC and registration on the 60 µm field
sf = d["se60_frame"]
G = 4  # work grid = SE binned 4x4 -> 1000 x 1000 px, 0.06 µm (same grid as the EDS maps nominally)
se_full = d["se60"]
se = se_full.reshape(1000, G, 1000, G).mean((1, 3))
gp = sf.px * G
SH = se.shape
ones = np.ones(SH, bool)
E = {k: v.astype(float) for k, v in d["eds60"].items()}

# 1a. QC: the file labelled "60 µm AFM" is the 20 µm field
a20 = afm.line_level(d["afm20"])
a60 = afm.line_level(d["afm60_labelled"])
qc = {"pixel_r_afm60_labelled_vs_afm20_same_pixels": float(np.corrcoef(a20.ravel(), a60.ravel())[0, 1])}
# direct test: if a60 were really 60 µm wide, its SE match would be at scale 60/500/gp px; if 20 µm, at 20/500/gp
for nm_, fov in [("as_labelled_60um", 60.0), ("as_20um", 20.0)]:
    z_ = ndi.zoom(a60, (fov / 500) / gp, order=1)
    if z_.shape[0] >= SH[0]:
        z_ = z_[: SH[0] - 50, : SH[1] - 50]
    ox_, oy_, pk_, ratio_ = R.global_offset(R.highpass(se, 15), ones, R.highpass(z_, 15), 0.5)
    qc[f"SE_NCC_peak_if_{nm_}"] = round(float(pk_), 3)
    qc[f"SE_NCC_peak_over_background_if_{nm_}"] = round(float(ratio_), 2)
qc["verdict"] = ("the 'afm_topography_retrace_60um' export contains the same ~20 µm field as the nested 20 µm scan "
                 "(high pixel r with the 20 µm file at zero shift; it only matches the SE image at 20 µm scale, and its "
                 "independent registration lands within nm of the 20 µm one). It is a differently processed copy of "
                 "the same scan, not a 60 µm AFM map; its metadata scale (60 µm) is wrong by 3x.")
SUMMARY["qc_afm60"] = qc
log("QC afm60", qc)

# 1b. EDS -> SE (same nominal frame): tile registration on Nb (filaments bright in SE)
nb_s = ndi.gaussian_filter(E["Nb"], 2)
reg_eds = R.register(R.highpass(se, 10), ones, R.highpass(nb_s, 10), (1.0, 1.0), moving_px_um=(gp, gp),
                     tile=200, step=100, search=40, min_ncc=0.2, kinds=("translation", "similarity", "affine"),
                     final_kind="affine")
shift_eds = np.array(reg_eds.model(np.array([500.0]), np.array([500.0]))).ravel() - 500
eds_tab = {"nominal_same_frame_um": R.eval_transform_on_cp(reg_eds.control_points, lambda c, r: (c, r), (gp, gp)),
           "shift_at_centre_um": (shift_eds * gp).round(3).tolist(), "n_control_points": len(reg_eds.control_points)}
for k, v in reg_eds.loo.items():
    eds_tab[f"ours_{k}_independent_holdout"] = v
eds_tab["internal_loo_residual (overlapping tiles; consistency only)"] = reg_eds.loo_internal
log("EDS->SE", {k: (round(v["median_um"], 3) if isinstance(v, dict) and "median_um" in v else "-") for k, v in eds_tab.items()})
EM = {k: R.warp_to_fixed(v, reg_eds.model, SH) for k, v in E.items()}
in_eds = np.isfinite(EM["Nb"])
EMs = {k: ndi.gaussian_filter(np.nan_to_num(v), 3) for k, v in EM.items()}

# 1c. AFM20 -> SE: global search at the true 20 µm scale, then tiles
af = d["afm20_frame_nominal"]
sc_afm = (gp / af.px, gp / af.py)  # moving px per fixed px
reg_afm = R.register(R.highpass(se, 15), ones, R.highpass(a20, 22), sc_afm, moving_px_um=(af.px, af.py),
                     tile=120, step=60, search=20, min_ncc=0.2, global_min_overlap=0.9)
reg_afm2 = R.register(R.highpass(se, 15), ones, R.highpass(a60, 22), sc_afm, moving_px_um=(af.px, af.py),
                      tile=120, step=60, search=20, min_ncc=0.2, global_min_overlap=0.9)


def nominal_afm(c, r):
    x, y = sf.to_world((np.asarray(c) + 0.5) * G - 0.5, (np.asarray(r) + 0.5) * G - 0.5)
    return af.to_pix(x, y)


afm_tab = {"stage_coordinates_nominal": R.eval_transform_on_cp(reg_afm.control_points, nominal_afm, (af.px, af.py)),
           "n_control_points": len(reg_afm.control_points), "notes": reg_afm.notes}
for k, v in reg_afm.loo.items():
    afm_tab[f"ours_{k}_independent_holdout"] = v
afm_tab["internal_loo_residual (overlapping tiles; consistency only)"] = reg_afm.loo_internal
rr, cc = np.mgrid[0:SH[0]:20, 0:SH[1]:20]
m1 = np.array(reg_afm.model(cc.ravel(), rr.ravel()))
m2 = np.array(reg_afm2.model(cc.ravel(), rr.ravel()))
ins = (m1[0] > 0) & (m1[0] < 500) & (m1[1] > 0) & (m1[1] < 500)
afm_tab["model_difference_two_AFM_copies_um"] = float(np.median(np.hypot(*(m1 - m2)[:, ins])) * af.px)
H = R.warp_to_fixed(a20, reg_afm.model, SH)
H2 = R.warp_to_fixed(a60, reg_afm2.model, SH)
PH = R.warp_to_fixed(d["afm20_phase"], reg_afm.model, SH)
in_afm = np.isfinite(H)
rows, cols = np.nonzero(in_afm)
x0w, y0w = sf.to_world(cols.min() * G, rows.min() * G)
afm_tab["registered_AFM_origin_stage_um"] = [round(float(x0w), 2), round(float(y0w), 2)]
afm_tab["nominal_AFM_origin_stage_um"] = [round(af.x0, 2), round(af.y0, 2)]
afm_tab["nominal_error_um"] = round(float(np.hypot(x0w - af.x0, y0w - af.y0)), 2)
SUMMARY["registration"] = {"EDS_to_SE": eds_tab, "AFM20_to_SE": afm_tab}
log("AFM20->SE", {k: (round(v["median_um"], 3) if isinstance(v, dict) and "median_um" in v else "-") for k, v in afm_tab.items() if k != "notes"})

# demonstration figure: the workflow catches two metadata errors in its own inputs
fig, ax = plt.subplots(1, 4, figsize=(21, 5.2))
show(ax[0], se, "SE 60 µm: AFM footprint from metadata (red) vs registered (yellow)")
cx_, cy_ = af.to_world(np.array([0, 499, 499, 0, 0]), np.array([0, 0, 499, 499, 0]))
pc_, pr_ = sf.to_pix(cx_, cy_)
ax[0].plot(np.asarray(pc_) / G, np.asarray(pr_) / G, "r-", lw=1.5)
ax[0].contour(in_afm, [0.5], colors="y", linewidths=1.5)
ax[0].set_xlim(0, SH[1]); ax[0].set_ylim(SH[0], 0)
ax[0].text(10, 40, f"metadata origin off by {afm_tab['nominal_error_um']:.0f} µm", color="r", fontsize=9,
           bbox=dict(fc="w", alpha=0.7))
show(ax[1], a20, "file 'afm_..._20um_500px' (20 µm)", cmap="cividis")
show(ax[2], a60, "file 'afm_..._60um_500px' (labelled 60 µm)", cmap="cividis")
sub_ = np.random.default_rng(0).choice(a20.size, 30000, replace=False)
ax[3].hexbin(a20.ravel()[sub_] * 1000, a60.ravel()[sub_] * 1000, gridsize=60, bins="log", cmap="Blues")
ax[3].set_xlabel("20 µm file, height (nm)"); ax[3].set_ylabel("'60 µm' file, same pixel (nm)")
ax[3].set_title(f"same pixels: r = {qc['pixel_r_afm60_labelled_vs_afm20_same_pixels']:.2f}; SE match NCC "
                f"{qc['SE_NCC_peak_if_as_20um']:.2f} at 20 µm vs {qc['SE_NCC_peak_if_as_labelled_60um']:.2f} at 60 µm", fontsize=8)
fig.suptitle("Wire: the '60 µm' AFM file is the 20 µm scan (scale wrong by 3x), and the AFM stage origin is off by "
             f"{afm_tab['nominal_error_um']:.0f} µm; both found from image content, not metadata", fontsize=11)
save(fig, OUT / "wire_00_afm_discrepancy.png")

# =========================================================== 2. EDS segmentation (material classes) + SE-only survey
thr_nb = gmm_threshold(EMs["Nb"][in_eds])
nb_rich = (EMs["Nb"] > thr_nb) & in_eds
nb_rich = morphology.remove_small_objects(morphology.remove_small_holes(nb_rich, 30), 30)
cu_rich = in_eds & ~ndi.binary_dilation(nb_rich, iterations=3)
# sub-element bundles: Nb-rich clusters at a coarser scale
bund = ndi.gaussian_filter(np.nan_to_num(EM["Nb"]), 12) > filters.threshold_otsu(ndi.gaussian_filter(np.nan_to_num(EM["Nb"]), 12)[in_eds])
bund = morphology.remove_small_objects(ndi.binary_fill_holes(bund) & in_eds, 400)
lab_b = measure.label(bund)
props_b = [q for q in measure.regionprops(lab_b) if q.area > 400]
inter_bundle = in_eds & ~ndi.binary_dilation(bund, iterations=8)
seg = {"Nb_threshold_gmm": thr_nb, "area_fraction_Nb_rich": float(nb_rich[in_eds].mean()),
       "n_subelement_bundles_in_field": len(props_b),
       "bundle_equiv_diameter_um_median": float(np.median([q.equivalent_diameter_area * gp for q in props_b])),
       "bundle_equiv_diameter_um_IQR": np.percentile([q.equivalent_diameter_area * gp for q in props_b], [25, 75]).tolist()}

# Sn location: inside bundles (with Nb) or in the Cu between bundles?
sn = EMs["Sn"]
res_sn = {}
res_sn["Sn_mean_in_bundles_over_inter_bundle_Cu"] = float(sn[bund].mean() / max(sn[inter_bundle].mean(), 1e-9))
per_b = np.array([sn[lab_b == q.label].mean() for q in props_b])
res_sn["per_bundle_Sn_mean_CV"] = float(per_b.std() / per_b.mean())
inside = bund & in_eds
sub = np.random.default_rng(0).choice(np.flatnonzero(inside.ravel()), 40000, replace=False)
s1 = ndi.gaussian_filter(np.nan_to_num(EM["Sn"]), 2).ravel()[sub]
res_sn["within_bundle_spearman_Sn_vs_Nb"] = float(spearmanr(s1, ndi.gaussian_filter(np.nan_to_num(EM["Nb"]), 2).ravel()[sub])[0])
res_sn["within_bundle_spearman_Sn_vs_Cu"] = float(spearmanr(s1, ndi.gaussian_filter(np.nan_to_num(EM["Cu"]), 2).ravel()[sub])[0])
# Ta: is there a barrier / dopant signal above noise?
ta = EMs["Ta"]
ta_raw = np.nan_to_num(EM["Ta"])
res_ta = {"fraction_nonzero_pixels": float((ta_raw[in_eds] > 0).mean()),
          "Ta_in_Nb_rich_over_Cu_rich": float(ta[nb_rich].mean() / max(ta[cu_rich].mean(), 1e-9)),
          "spearman_Ta_vs_Nb_sigma3": float(spearmanr(ta.ravel()[sub], EMs["Nb"].ravel()[sub])[0])}
res_ta["verdict"] = ("Ta map is sparse counts (mostly zeros); it follows Nb weakly -> consistent with a Ta-doped "
                     "Nb(-Ta) filament alloy or Nb-L/Ta-M deconvolution cross-talk; no continuous Ta barrier is "
                     "visible in this 60 µm field. Unresolved without a spectrum cube.")
SUMMARY["eds_classes_60um"] = {"segmentation": seg, "Sn": res_sn, "Ta": res_ta,
                               "classification": {
                                   "Cu-rich, Nb/Sn-poor (between sub-elements)": "Cu matrix / stabiliser-type copper",
                                   "Nb-rich + Sn-rich clusters": "Nb-bearing sub-elements with co-located Sn (consistent with, not proof of, Nb3Sn)",
                                   "confidence": "high for Cu vs Nb-bearing (both maps, strong bimodality); medium for "
                                                 "'reacted Nb3Sn' (Sn/Nb co-location only; stoichiometry not measurable "
                                                 "from min-max scaled maps)"}}
log("EDS classes", seg, res_sn, {k: v for k, v in res_ta.items() if k != "verdict"})

# SE-only survey segmentation (what the survey alone would give)
se_s = ndi.gaussian_filter(se, 2)
tex = np.sqrt(ndi.uniform_filter((se - ndi.gaussian_filter(se, 1.5)) ** 2, 9))
Xs = [features.robust_z(se_s), features.robust_z(tex)]
lab_k = features.kmeans_segment(Xs, ones, k=2)[0]
k_bright = int(np.argmax([se_s[lab_k == k].mean() for k in range(2)]))
se_fil = morphology.remove_small_objects(lab_k == k_bright, 30)
se_fil_eds_res = ndi.gaussian_filter(se_fil.astype(float), 3) > 0.5
ov = in_eds
se_bund = ndi.gaussian_filter(se_fil.astype(float), 12) > filters.threshold_otsu(ndi.gaussian_filter(se_fil.astype(float), 12))
seg_cmp = {"dice_SE_filament_vs_EDS_Nb_rich_pixel": workflow.dice(se_fil_eds_res & ov, nb_rich & ov),
           "dice_SE_bundles_vs_EDS_bundles": workflow.dice(se_bund & ov, bund & ov),
           "object_match_SE_bundles_one_to_one_iou>=0.5": workflow.object_match(measure.label(se_bund & ov),
                                                                                  measure.label(bund & ov), 0.5)}
SUMMARY["survey_vs_eds_segmentation"] = seg_cmp
log("SE vs EDS seg", seg_cmp)

# =========================================================== 3. AFM relief / phase by material class (20 µm field)
ok_afm = ndi.binary_erosion(in_afm & in_eds, iterations=8)
Hn = H * 1000  # nm
dh, dh_ci = block_boot_diff(Hn, nb_rich, cu_rich, ok_afm)
dh2, _ = block_boot_diff(H2 * 1000, nb_rich, cu_rich, ok_afm & np.isfinite(H2))
dph, dph_ci = block_boot_diff(PH, nb_rich, cu_rich, ok_afm)
Hs = ndi.gaussian_filter(np.nan_to_num(H), 1.5)
gy_, gx_ = np.gradient(Hs, gp)
slope = np.hypot(gx_, gy_)
phd = np.abs(PH - np.nanmedian(PH[ok_afm]))
rel = {"dh_Nb_rich_minus_Cu_nm": dh, "dh_ci95_block_bootstrap": dh_ci, "dh_from_second_AFM_copy_nm": dh2,
       "Sq_nm_Nb_rich": afm.roughness(np.where(ok_afm & nb_rich, H, np.nan))["Sq"] * 1000,
       "Sq_nm_Cu_rich": afm.roughness(np.where(ok_afm & cu_rich, H, np.nan))["Sq"] * 1000,
       "phase_Nb_minus_Cu_rad": dph, "phase_ci95": dph_ci,
       "spearman_|phase dev|_vs_slope": float(spearmanr(phd[ok_afm][::7], slope[ok_afm][::7])[0])}
ok2 = ok_afm & np.isfinite(H2)
rel["repeat_AFM_copy_pixel_r"] = float(np.corrcoef(Hn[ok2], H2[ok2] * 1000)[0, 1])
rel["interpretation"] = ("Nb-bearing sub-elements stand proud of the Cu (polishing relief: hard Nb3Sn/Nb vs soft Cu), so "
                         "SE/AFM bright-dark patterns at this scale mix composition with topography; phase contrast "
                         "concentrates on slopes/edges (topographic cross-talk), so phase alone is not a material label.")
SUMMARY["afm_relief_by_class"] = rel
log("AFM relief", {k: v for k, v in rel.items() if k != "interpretation"})

# =========================================================== 4. Task 1: what explains SE contrast here?
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
okt = ok_afm
idx = np.random.default_rng(1).choice(np.flatnonzero(okt.ravel()), min(50000, okt.sum()), replace=False)
blk = bsd.block_split(SH, okt, 4, 0)[0].ravel()[idx]
geo = np.stack([slope.ravel()[idx], ndi.laplace(Hs).ravel()[idx], (Hs - ndi.gaussian_filter(Hs, 25)).ravel()[idx],
                gx_.ravel()[idx], gy_.ravel()[idx]], 1)
chem = np.stack([ndi.gaussian_filter(np.nan_to_num(EM[k]), 2).ravel()[idx] for k in ("Cu", "Nb", "Sn")], 1)
t1 = {}
for yn, yimg in [("SE", se)]:
    yv = ndi.gaussian_filter(yimg, 2).ravel()[idx]
    t1[yn] = {}
    for fsn, X in [("geometry(AFM)", geo), ("chemistry(EDS)", chem), ("geometry+chemistry", np.c_[geo, chem])]:
        r2 = []
        for fold in (0, 1):
            trm = blk if fold == 0 else ~blk
            mdl = RandomForestRegressor(200, min_samples_leaf=20, random_state=0, n_jobs=-1).fit(X[trm], yv[trm])
            r2.append(1 - np.mean((mdl.predict(X[~trm]) - yv[~trm]) ** 2) / np.var(yv[~trm]))
        t1[yn][fsn] = float(np.mean(r2))
    log("  task1", yn, {k: round(v, 3) for k, v in t1[yn].items()})
eff = {}
for nm, img in [("SE", se_s), ("AFM_height", np.nan_to_num(Hn)), ("AFM_phase", np.nan_to_num(PH))]:
    a, b = img[ok_afm & nb_rich], img[ok_afm & cu_rich]
    eff[nm] = float((np.median(a) - np.median(b)) / (1.4826 * np.median(np.abs(b - np.median(b))) + 1e-12))
SUMMARY["task1"] = {"r2_blockCV_SE": t1, "class_effect_size_Nb_vs_Cu_MAD": eff,
                    "note": "R2 from 2-fold checkerboard block CV inside the registered AFM footprint (0.06 µm grid)"}

# =========================================================== 5. Task 3: query on the wire (AFM footprint)
QUERY = "Find Nb-rich filament regions with notable surface relief and recommend where to measure roughness"
qp = planner.parse_query(QUERY)
WIN_UM, STRIDE_UM = 2.0, 1.0
wpx, spx = int(round(WIN_UM / gp)), int(round(STRIDE_UM / gp))
cand = []
se_grad = np.hypot(*np.gradient(se_s))
for r0 in range(0, SH[0] - wpx + 1, spx):
    for c0 in range(0, SH[1] - wpx + 1, spx):
        sl = (slice(r0, r0 + wpx), slice(c0, c0 + wpx))
        if not ok_afm[sl].all():
            continue
        sq = afm.roughness(H[sl])["Sq"] * 1000
        sq2 = afm.roughness(H2[sl])["Sq"] * 1000 if np.isfinite(H2[sl]).all() else np.nan
        nbv = float(EMs["Nb"][sl].mean())
        sv = [se_s[sl].mean(), se_s[sl].std(), tex[sl].mean(), np.sqrt(np.mean(se_grad[sl] ** 2)), se_fil[sl].mean()]
        x, y = sf.to_world((c0 + wpx / 2) * G, (r0 + wpx / 2) * G)
        cand.append((x, y, c0, r0, nbv, sq, sq2, *sv))
cand = np.array(cand)
# measurement model: the replay reveals exactly what it charges for (same instrument model as brass)
EDS_PX_UM, EDS_DWELL_S, EDS_OVERHEAD_S = 0.44, 0.5, 10.0   # brass map pitch / live time (no wire metadata: assumed)
N_EDS_PX = (WIN_UM / EDS_PX_UM) ** 2
AFM_LINES, AFM_LINE_S, AFM_OVERHEAD_S = 64, 2.0, 60.0      # 31 nm px at 0.5 Hz (brass metadata); overhead assumed
COST = {"nb": N_EDS_PX * EDS_DWELL_S + EDS_OVERHEAD_S, "relief": AFM_LINES * AFM_LINE_S + AFM_OVERHEAD_S}
rk = lambda v: np.argsort(np.argsort(v)) / max(len(v) - 1, 1)  # noqa: E731
budgets = np.arange(0, 3601, 120.0)


def task3_fold(cal, ev):
    """Thresholds from `cal` windows only; replay all policies on `ev` windows."""
    sq_noise = float(np.nanstd(cand[cal, 5] - cand[cal, 6]) / np.sqrt(2))
    rel_thr = float(max(np.percentile(cand[cal, 5], 75), 3 * sq_noise))
    thr_nb_cal = float(gmm_threshold(cand[cal, 4]))
    # survey-only chemistry decision for the SE->AFM policy: SE filament-fraction cut chosen on the calibration half
    nb_lab_cal = cand[cal, 4] >= thr_nb_cal
    grid_f = np.linspace(0.05, 0.95, 91)
    bal = [0.5 * ((cand[cal, 11] >= f)[nb_lab_cal].mean() + (cand[cal, 11] < f)[~nb_lab_cal].mean()) for f in grid_f]
    f_se = float(grid_f[int(np.argmax(bal))])
    cs_ = planner.CandidateSet(xy_um=cand[ev, :2], size_um=WIN_UM, survey=cand[ev, 7:],
                               survey_names=["se_mean", "se_std", "se_texture", "se_gradient_rms", "se_filament_fraction"],
                               hidden={"nb": cand[ev, 4], "relief": cand[ev, 5]},
                               hidden_noise={"nb": 0.02, "relief": sq_noise}, cost_s=COST,
                               thresholds={"nb": ("high", thr_nb_cal), "relief": ("high", rel_thr)},
                               se_contrast=cand[ev, 8])
    pri = {"nb": 0.05 + 0.9 * rk(cs_.survey[:, 4]), "relief": 0.05 + 0.9 * rk(cs_.survey[:, 3])}
    se_nb = cs_.survey[:, 4] >= f_se
    cmp_f = planner.compare_policies(cs_, budgets, priors=pri, n_seeds=20,
                                     variants={"se_to_afm_no_eds": {"policy": "bayes", "skip": {"nb": se_nb},
                                                                    "priors": {"relief": pri["relief"]}}})
    info = {"n_calibration": int(len(cal)), "n_evaluation": int(len(ev)),
            "n_targets": int(sum(cs_.is_target(i) for i in range(cs_.n))),
            "Nb_threshold_au": thr_nb_cal, "relief_threshold_nm": rel_thr, "relief_noise_nm": sq_noise,
            "se_filament_fraction_cut": f_se, "se_cut_calibration_balanced_accuracy": float(max(bal)),
            "se_vs_eds_agreement_eval_half": float((se_nb == (cs_.hidden["nb"] >= thr_nb_cal)).mean()),
            "survey_prior_spearman": {"nb": float(spearmanr(pri["nb"], cs_.hidden["nb"])[0]),
                                      "relief": float(spearmanr(pri["relief"], cs_.hidden["relief"])[0])}}
    return cs_, cmp_f, info


folds, x_split = planner.calibration_folds(cand[:, :2], WIN_UM, axis=0)
F3 = [task3_fold(c_, e_) for c_, e_ in folds]
cmp_ = planner.merge_folds([f_[1] for f_ in F3])
cs = F3[0][0]
n_targets = int(sum(f_[2]["n_targets"] for f_ in F3))
SUMMARY["task3"] = {"query": QUERY, "parsed": qp,
                    "design": f"two-fold cross-fitting at x = {x_split:.1f} µm: thresholds from one half, replay on the "
                              "other, then roles swapped; windows crossing the split are dropped; 20 paired noise seeds "
                              "per fold; all policies see identical noise per seed",
                    "folds": [f_[2] for f_ in F3],
                    "target_definition": {"Nb-rich": "window mean Nb map (a.u., sigma 3) >= GMM midpoint of the calibration half",
                                          "notable relief": "AFM Sq (2 µm plane-levelled) >= 75th pct of the calibration half "
                                                            "and >= 3x copy-to-copy difference (the two copies are the same "
                                                            "scan processed differently: a processing, not a repeat, uncertainty)"},
                    "measurement_model": {"EDS": f"mini-map {N_EDS_PX:.0f} px x {EDS_DWELL_S} s + {EDS_OVERHEAD_S:.0f} s = {COST['nb']:.0f} s (assumed from brass metadata)",
                                          "AFM": f"{AFM_LINES} lines x {AFM_LINE_S:.0f} s + {AFM_OVERHEAD_S:.0f} s = {COST['relief']:.0f} s"},
                    "se_to_afm_policy": "skip EDS; a window counts as Nb-rich if its SE filament fraction passes a cut "
                                        "chosen on the calibration half (balanced accuracy); only AFM is paid for",
                    "costs_s": COST, "policy_comparison": planner.summarise(cmp_, budgets, n_targets)}
log("task3", n_targets, "targets", {k: (round(v["auc_norm_mean"], 2), v.get("false_confirmations_at_max_budget"),
                                     v.get("paired_auc_diff_vs_bayes"))
                                     for k, v in SUMMARY["task3"]["policy_comparison"].items() if isinstance(v, dict)})
run = cmp_["bayes"]["runs"][0]
SUMMARY["task3_recommendations"] = [
    {"rank": i + 1, "x_um": float(cs.xy_um[j, 0]), "y_um": float(cs.xy_um[j, 1]), "Nb_map_au": float(cs.hidden["nb"][j]),
     "Sq_nm": float(cs.hidden["relief"][j]), "true_target": cs.is_target(j),
     "recommendation": f"AFM 2x2 µm, {AFM_LINES}x{AFM_LINES} px at 0.5 Hz ({COST['relief']:.0f} s), plane-level; keep >= 0.3 µm "
                       "from the Nb/Cu edge to separate step height from roughness"}
    for i, j in enumerate(run["confirmed"])]

# =========================================================== 6. 700 µm overview (independent experiment; NOT registered to 60 µm)
f7 = d["se700_frame"]
p7x, p7y = f7.px, f7.py
E7 = {k: ndi.gaussian_filter(v.astype(float), 3) for k, v in d["eds700"].items()}
se7 = d["se700"].astype(float)
SUMMARY["dataset_notes"].append(f"se_700um contains {int((~np.isfinite(se7)).sum())} non-finite pixels (filled with the median)")
se7 = np.where(np.isfinite(se7), se7, np.nanmedian(se7))
ones7 = np.ones(se7.shape, bool)


def otsu_mask(a, m=None):
    return a > filters.threshold_otsu(a[m] if m is not None else a)


mount = otsu_mask(E7["Si"] + E7["Al"] + E7["O"])
metal = otsu_mask(E7["Cu"]) | otsu_mask(E7["Nb"]) | otsu_mask(E7["Sn"])
wire = morphology.remove_small_objects(ndi.binary_fill_holes(ndi.binary_closing(metal & ~mount, iterations=4)), 5000)
lw = measure.label(wire)
wire = lw == (np.argmax(np.bincount(lw.ravel())[1:]) + 1)
sn7 = ndi.gaussian_filter(d["eds700"]["Sn"].astype(float), 8)
core = ndi.binary_fill_holes(ndi.binary_closing((sn7 > filters.threshold_otsu(sn7[wire])) & wire, iterations=6))
lc = measure.label(core)
core = lc == (np.argmax(np.bincount(lc.ravel())[1:]) + 1)
nb7 = ndi.gaussian_filter(d["eds700"]["Nb"].astype(float), 1.5)
band = ndi.binary_dilation(core, iterations=25) & ~ndi.binary_erosion(core, iterations=25) & wire
thr_bar = filters.threshold_otsu(nb7[band])
barrier = (nb7 > thr_bar) & band
barrier = morphology.remove_small_objects(barrier, 50)
stab = wire & ~ndi.binary_dilation(core | barrier, iterations=2)
pw, pc = measure.regionprops(wire.astype(int))[0], measure.regionprops(core.astype(int))[0]
pxa = p7x * p7y
cu_noncu = float(stab.sum() / (wire.sum() - stab.sum()))
# barrier profile vs angle: radial Nb profile across the core edge (averaged over +-2 deg), FWHM and integrated Nb
cy, cx = pc.centroid
rc = np.sqrt(core.sum() / np.pi)
step = 0.25
ang = np.deg2rad(np.arange(0, 360, 1.0))
radii = np.arange(rc - 45, rc + 45, step)
nb1 = ndi.gaussian_filter(d["eds700"]["Nb"].astype(float), 1.0)
pols, cores = [], []
for dd in np.deg2rad(np.arange(-2, 3, 1.0)):
    RR, AA = np.meshgrid(radii, ang + dd)
    ys, xs = cy + RR * np.sin(AA), cx + RR * np.cos(AA)
    pols.append(ndi.map_coordinates(nb1, [ys, xs], order=1))
    cores.append(ndi.map_coordinates(core.astype(float), [ys, xs], order=0))
nb_pol = np.mean(pols, 0)
core_pol = cores[2]
pxl = np.sqrt(p7x * p7y)
thick_um, integ, peak_nb, r_peak = (np.full(len(ang), np.nan) for _ in range(4))
for i in range(len(ang)):
    inside = np.flatnonzero(core_pol[i] > 0.5)
    if not len(inside):
        continue
    ie = inside.max()                                     # core edge along this ray
    w = np.arange(max(ie - int(10 / step), 0), min(ie + int(10 / step), len(radii) - 1))
    k = w[np.argmax(nb_pol[i, w])]
    out = nb_pol[i, min(k + int(8 / step), len(radii) - 1): min(k + int(20 / step), len(radii))]
    base = float(np.median(out)) if len(out) else 0.0
    half = base + (nb_pol[i, k] - base) / 2
    a = k
    while a > max(k - int(10 / step), 0) and nb_pol[i, a] > half:
        a -= 1
    b = k
    while b < len(radii) - 1 and nb_pol[i, b] > half:
        b += 1
    thick_um[i] = (b - a) * step * pxl
    integ[i] = float(np.sum(np.clip(nb_pol[i, a:b + 1] - base, 0, None)) * step * pxl)
    peak_nb[i], r_peak[i] = nb_pol[i, k] - base, radii[k]
integ_rel = integ / np.nanmedian(integ)
order_thin = np.argsort(np.nan_to_num(integ_rel, nan=9))
thin_sites = []
used = []
for i in order_thin:
    if any(min(abs(i - u), 360 - abs(i - u)) < 15 for u in used):
        continue
    used.append(i)
    yy_, xx_ = cy + r_peak[i] * np.sin(ang[i]), cx + r_peak[i] * np.cos(ang[i])
    X_, Y_ = f7.to_world(xx_, yy_)
    thin_sites.append({"angle_deg": int(i), "barrier_FWHM_um": float(thick_um[i]),
                       "integrated_Nb_relative_to_median": float(integ_rel[i]), "peak_Nb_above_Cu_au": float(peak_nb[i]),
                       "stage_x_um": float(X_), "stage_y_um": float(Y_), "pixel_xy": [float(xx_), float(yy_)],
                       "status": "CANDIDATE thinning site (0.7 µm pixels; continuity not established)",
                       "recommendation": "high-res SE + EDS line scan across the barrier (e.g. 10 µm field, 20 nm px) "
                                         "to test continuity; if thin or broken, Sn could reach the stabiliser Cu "
                                         "(RRR loss)"})
    if len(thin_sites) == 3:
        break
# sub-element pitch in both experiments (scale consistency without registration)
core_in = ndi.binary_erosion(core, iterations=15)
pitch700, prof700 = autocorr_pitch(ndi.gaussian_filter(d["eds700"]["Sn"].astype(float), 1), core_in, np.sqrt(pxa), 40)
pitch60, prof60 = autocorr_pitch(ndi.gaussian_filter(np.nan_to_num(EM["Nb"]), 4), in_eds, gp, 330)
n_sub_est = float(core.sum() * pxa / (np.sqrt(3) / 2 * pitch700 ** 2)) if np.isfinite(pitch700) else np.nan
# SE-only (survey) segmentation of the wire disk vs EDS
se7s = ndi.gaussian_filter(se7, 4)
se_wire = ndi.binary_fill_holes(se7s < filters.threshold_otsu(se7s))
ls_ = measure.label(se_wire)
se_wire = ls_ == (np.argmax(np.bincount(ls_.ravel())[1:]) + 1)
ox7, oy7, pk7, rt7 = R.global_offset(R.highpass(-se7s, 30), ones7, R.highpass(wire.astype(float) * 1.0, 30), 0.5)
ov7 = {"wire_equiv_diameter_um": float(pw.equivalent_diameter_area * np.sqrt(pxa)),
       "wire_eccentricity": float(pw.eccentricity),
       "core_equiv_diameter_um": float(pc.equivalent_diameter_area * np.sqrt(pxa)),
       "core_eccentricity": float(pc.eccentricity),
       "area_fractions": {"Cu_stabiliser": float(stab.sum() / wire.sum()), "barrier": float(barrier.sum() / wire.sum()),
                          "core": float(core.sum() / wire.sum())},
       "Cu_to_nonCu_area_ratio": cu_noncu,
       "barrier_FWHM_um": {"median": float(np.nanmedian(thick_um)), "p5": float(np.nanpercentile(thick_um, 5)),
                                "p95": float(np.nanpercentile(thick_um, 95)),
                                "angles_below_2px": int((thick_um < 2 * pxl).sum()),
                                "integrated_Nb_rel_p5": float(np.nanpercentile(integ_rel, 5)),
                                "angles_integrated_below_half_median": int((integ_rel < 0.5).sum()),
                                "resolution_note": "0.7 µm EDS pixels + ~1-2 µm interaction volume: thickness < ~2 µm is at "
                                                   "the resolution limit (lower confidence)"},
       "thinnest_barrier_sites": thin_sites,
       "subelement_pitch_um_700um_field": pitch700, "subelement_pitch_um_60um_field": pitch60,
       "estimated_n_subelements": n_sub_est,
       "SE_vs_EDS_wire_dice": workflow.dice(se_wire, wire),
       "SE_vs_EDS_global_offset_px": [int(ox7), int(oy7)],
       "mount_elements": "Si, Al, O outside the wire (filled mount / polishing residue); C and N maps are near-empty "
                         "(light-element detection poor) -> mount chemistry only partially characterised",
       "note": "independent experiment (Wire11): compared with Wire10 only through scale-invariant quantities (pitch)"}
SUMMARY["overview_700um"] = ov7
log("700um", {k: v for k, v in ov7.items() if k not in ("thinnest_barrier_sites", "mount_elements", "note")})

# =========================================================== 7. confidence vs channel and scale (Task 4)
SUMMARY["confidence_by_scale"] = [
    {"conclusion": "Cu matrix vs Nb-bearing sub-elements", "scale": "60 µm (0.06 µm px)", "signals": "EDS Cu+Nb maps; SE survey",
     "metric": f"EDS bimodal; SE-vs-EDS bundle Dice {seg_cmp['dice_SE_bundles_vs_EDS_bundles']:.2f}", "confidence": "high"},
    {"conclusion": "Sn is co-located with the Nb sub-elements (phase identity not determined)", "scale": "60 µm",
     "signals": "EDS Sn vs Nb/Cu co-location", "metric": f"Sn bundle/inter-bundle {res_sn['Sn_mean_in_bundles_over_inter_bundle_Cu']:.1f}x",
     "confidence": "medium (no stoichiometry: maps min-max scaled; interaction volume ~1 µm blurs filaments)"},
    {"conclusion": "Ta barrier / dopant", "scale": "60 µm", "signals": "EDS Ta (sparse)", "metric": "sparse counts",
     "confidence": "unresolved"},
    {"conclusion": "sub-elements stand proud of Cu (polishing relief)", "scale": "20 µm AFM",
     "signals": "AFM height by EDS class", "metric": f"dh = {dh:.0f} nm, 95% CI {dh_ci[0]:.0f}..{dh_ci[1]:.0f}", "confidence": "high"},
    {"conclusion": "SE contrast is mixed composition + relief", "scale": "20 µm AFM footprint",
     "signals": "RF R2 SE ~ AFM / EDS", "metric": str({k: round(v, 2) for k, v in t1["SE"].items()}), "confidence": "medium"},
    {"conclusion": "wire architecture (stabiliser / barrier / core)", "scale": "700 µm (0.7 µm px)",
     "signals": "EDS Cu, Nb, Sn; SE disk", "metric": f"Cu:non-Cu {cu_noncu:.2f}; SE-EDS wire Dice {ov7['SE_vs_EDS_wire_dice']:.2f}; barrier FWHM median "
               f"{np.nanmedian(thick_um):.1f} µm",
     "confidence": "high for geometry; medium for barrier thickness near the 0.7 µm pixel limit"},
    {"conclusion": "same wire design in both experiments", "scale": "60 vs 700 µm",
     "signals": "sub-element pitch (autocorrelation)", "metric": f"{pitch60:.1f} vs {pitch700:.1f} µm",
     "confidence": "medium (scale-invariant check only; experiments deliberately not registered)"},
]

# =========================================================== figures
fig, ax = plt.subplots(2, 4, figsize=(21, 10.5))
show(ax[0, 0], se, "SE 60 µm (binned) + registered AFM 20 µm footprint (y)")
ax[0, 0].contour(in_afm, [0.5], colors="y", linewidths=1.2)
scalebar(ax[0, 0], gp, 10, shape=SH)
rgb = np.dstack([np.clip(np.nan_to_num(EMs[k]) / np.percentile(EMs[k][in_eds], 99.5), 0, 1) for k in ("Cu", "Nb", "Sn")])
ax[0, 1].imshow(rgb); ax[0, 1].set_title("EDS (registered): R=Cu G=Nb B=Sn; white = bundles", fontsize=9); ax[0, 1].axis("off")
ax[0, 1].contour(bund, [0.5], colors="w", linewidths=0.7)
show(ax[0, 2], se, f"SE-only filaments (c) vs EDS Nb-rich (m); Dice {seg_cmp['dice_SE_filament_vs_EDS_Nb_rich_pixel']:.2f}")
ax[0, 2].contour(se_fil_eds_res, [0.5], colors="c", linewidths=0.4)
ax[0, 2].contour(nb_rich, [0.5], colors="m", linewidths=0.4)
sl_ = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
show(ax[0, 3], Hn[sl_], "AFM 20 µm height (nm) + EDS Nb-rich edge", cmap="cividis", cbar=True)
ax[0, 3].contour(nb_rich[sl_], [0.5], colors="r", linewidths=0.6)
show(ax[1, 0], PH[sl_], "AFM phase (rad): edge/slope dominated", cmap="twilight", cbar=True)
for k_, (m_, col) in enumerate([(nb_rich, "C3"), (cu_rich, "C0")]):
    v_ = Hn[ok_afm & m_]
    ax[1, 1].hist(v_ - np.median(Hn[ok_afm & cu_rich]), 120, histtype="step", density=True, color=col,
                  label=["Nb-rich (EDS)", "Cu-rich (EDS)"][k_])
ax[1, 1].set_xlabel("height relative to Cu median (nm)"); ax[1, 1].legend(fontsize=8)
ax[1, 1].set_title(f"relief by EDS class: dh = {dh:.0f} nm [{dh_ci[0]:.0f}, {dh_ci[1]:.0f}]", fontsize=9)
ks = list(t1["SE"].keys())
ax[1, 2].bar(range(3), [t1["SE"][k] for k in ks], color=["C1", "C2", "C4"])
ax[1, 2].set_xticks(range(3)); ax[1, 2].set_xticklabels(ks, fontsize=8); ax[1, 2].set_ylabel("held-out R2 (SE)")
ax[1, 2].set_title("Task 1: what explains SE contrast (block CV)", fontsize=9)
for pol, col in [("bayes", "C3"), ("se_to_afm_no_eds", "C4"), ("se_only", "C1"), ("grid", "C2"), ("random", "C0")]:
    m_, s_ = np.array(cmp_[pol]["mean"]), np.array(cmp_[pol]["sd"])
    ax[1, 3].plot(budgets / 60, m_, color=col, label=pol)
    ax[1, 3].fill_between(budgets / 60, m_ - s_, m_ + s_, color=col, alpha=0.15)
fa = np.array(cmp_["se_to_afm_no_eds"]["all"]).mean(0)
ax[1, 3].plot(budgets / 60, fa, color="C4", ls=":", label="se_to_afm: all confirmations (incl. false)")
ax[1, 3].set_xlabel("time budget (min)"); ax[1, 3].set_ylabel("confirmed true targets"); ax[1, 3].legend(fontsize=7)
ax[1, 3].set_title(f"Replay, 2 cross-fit folds x 20 paired seeds ({n_targets} targets in total)", fontsize=9)
save(fig, OUT / "wire_60um.png")

fig, ax = plt.subplots(1, 4, figsize=(22, 5.6))
rgb7 = np.dstack([np.clip(E7[k] / np.percentile(E7[k], 99.5), 0, 1) for k in ("Cu", "Nb", "Sn")])
ax[0].imshow(rgb7); ax[0].set_title("700 µm EDS: R=Cu G=Nb B=Sn", fontsize=9); ax[0].axis("off")
seg7 = np.zeros(se7.shape); seg7[wire] = 1; seg7[core] = 2; seg7[barrier] = 3
show(ax[1], seg7, f"segmentation: stabiliser / core / barrier  (Cu:non-Cu {cu_noncu:.2f})", cmap="viridis", pct=(0, 100))
for s_ in thin_sites:
    ax[1].plot(*s_["pixel_xy"], "r+", ms=14, mew=2)
ax[1].contour(se_wire, [0.5], colors="w", linewidths=0.6)
ax[2].plot(np.arange(360), thick_um, lw=0.8, label="FWHM (µm)")
ax[2].plot(np.arange(360), integ_rel * np.nanmedian(thick_um), lw=0.8, label="integrated Nb (rel., scaled)")
ax[2].axhline(2 * pxl, color="k", ls=":", label="2-pixel limit")
for s_ in thin_sites:
    ax[2].plot(s_["angle_deg"], s_["integrated_Nb_relative_to_median"] * np.nanmedian(thick_um), "r+", ms=12, mew=2)
ax[2].set_xlabel("angle (deg)"); ax[2].set_ylabel("Nb barrier (µm)"); ax[2].legend(fontsize=8)
ax[2].set_title("barrier continuity; + = recommended high-res sites", fontsize=9)
ax[3].plot(np.arange(len(prof60)) * gp, prof60, label=f"60 µm field Nb (pitch {pitch60:.1f} µm)")
ax[3].plot(np.arange(len(prof700)) * np.sqrt(pxa), prof700, label=f"700 µm field Sn (pitch {pitch700:.1f} µm)")
ax[3].set_xlim(0, 30); ax[3].set_xlabel("lag (µm)"); ax[3].set_ylabel("autocorrelation"); ax[3].legend(fontsize=8)
ax[3].set_title("sub-element pitch: cross-scale consistency (no registration)", fontsize=9)
save(fig, OUT / "wire_700um.png")

dump_json(SUMMARY, OUT / "summary.json")
log("ALL DONE")
