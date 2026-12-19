"""Brass pit chemistry: is the pit chemically distinct from the same-phase brass around it?

python run_brass_pit.py      (needs results/brass/cache_core.npz from run_brass.py)
-> results/brass_pit/*.png, *.csv, pit_chemistry.json, frozen_masks.npz

Order of operations (the order is the protocol):
  1. EDS -> SEM registration that never sees the pit (pit region excluded).
  2. Pit / floor / wall / rim / control masks from AFM topography only; written to disk
     with a SHA-256 hash BEFORE any chemical number is computed.
  3. Native-pixel EDS: Poisson check, per-pixel K-line fit, ROI spectra, artefacts, detection limits.
  4. Controls: conventional ring, same-phase (leave-self-out labels), shape-matched placebo pits,
     outside-inpainted expectation; registration / footprint perturbations.
  5. Geometry: slope vs X-ray yield across the field; ray-traced exit-path absorption with
     unknown detector azimuth / take-off scanned; model comparison.
  6. Hypothesis table and next measurement.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

sys.path.insert(0, str(Path(__file__).parent))
from fsw import bsd, eds, io, pitchem as P  # noqa: E402
from fsw.plotting import dump_json, plt, save  # noqa: E402

OUT = Path(__file__).parent / "results" / "brass_pit"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path(__file__).parent / "results" / "brass" / "cache_core.npz"
RNG = np.random.default_rng(20261217)
T0 = time.time()
J: dict = {"protocol": __doc__.strip().splitlines()[0]}
plt.rcParams.update({"savefig.dpi": 300, "font.size": 9})

# pre-specified analysis constants (fixed before looking at pit chemistry)
EQUIV_MARGIN_WT = 1.5      # wt% Cu: ~1/4 of the alpha-beta contrast; larger than within-phase spread
PURITY_MAJ = 0.5           # an EDS pixel "supports" a region if >= 50 % of its footprint lies in it
PURITY_PURE = 0.8
BUFFER_UM = 1.5            # no control pixel within 1.5 µm of the pit
SIGMA_K_UM = 0.15          # lateral X-ray source spread (1 sigma) for Cu/Zn K at 15 kV (see J["footprint"])
J["prespecified"] = {"equivalence_margin_wt_pct_Cu": EQUIV_MARGIN_WT, "purity_majority": PURITY_MAJ,
                     "purity_pure": PURITY_PURE, "control_buffer_um": BUFFER_UM, "sigma_K_um": SIGMA_K_UM,
                     "margin_rationale": "alpha-beta contrast is 6.9 wt%; within-phase GMM s.d. 1.1 wt%; a Cu enrichment / "
                                         "dezincification of metallurgical relevance would exceed 1.5 wt%"}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def sha(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# =========================================================== 0. load
d = io.load_brass()
sf, af, ef = d["sem_frame"], d["afm_frame"], d["eds_frame"]
SH = sf.shape
dec = bsd.decompose(d["bsd"])
S, vb = dec["S"], dec["valid"]
cc_ = np.load(CACHE)
H = cc_["H"] * 1000.0          # nm, AFM trace on SEM grid (quadratic registration, run_brass.py)
Hret = cc_["Hret"] * 1000.0
in_afm = np.isfinite(H) & np.isfinite(Hret)
cube = np.asarray(d["eds_cube"], float)
E = d["eds_energy"]
Ek = E / 1000.0
lt = d["eds_live_time"]
NE = ef.shape
epx = ef.px
er, ecn = np.mgrid[0:NE[0], 0:NE[1]]
EX0, EY0 = ef.to_world(ecn, er)
J["inputs"] = {"eds_cube_shape": list(cube.shape), "eds_pixel_um": epx, "sem_pixel_um": sf.px,
               "afm_on_sem": "results/brass/cache_core.npz (AFM trace/retrace, quadratic tile registration, "
                             "buffered hold-out 0.016 µm, feature landmarks 0.12 µm)"}
log("loaded")

# survey location of the large dark object (SE+BSD survey, run_brass.py) -> centre for the search only
sb = json.load(open(Path(__file__).parent / "results" / "brass" / "summary.json", encoding="utf-8"))
inc = sb["survey_features"]["inclusion"]
PX, PY = inc["x_um"], inc["y_um"]
pc_, pr_ = sf.to_pix(PX, PY)

# =========================================================== 1. EDS -> SEM registration without the pit
tot = cube.sum(-1)
cum = cube.sum((0, 1))
cal = eds.calibrate_k_templates(E, cum)
fit = eds.fit_lines_cube(cube, E, cal)
fcu, fcu_sd, _ = eds.cu_fraction(fit["Cu Ka"], fit["Zn Ka"], fit["Cu Ka_sd"], fit["Zn Ka_sd"])
fcu, fcu_sd = fcu * 100, fcu_sd * 100        # wt% Cu (standardless, Cu/(Cu+Zn))

Sfix = np.where(vb, S, np.nanmedian(S))
Sb = ndi.gaussian_filter(Sfix, epx / sf.px / 2.0)
comp = d["bsd_composition"]
compb = ndi.gaussian_filter(np.where(vb, comp, np.nanmedian(comp)), epx / sf.px / 2.0)
Hz = np.where(in_afm, H, 0.0)
gy_, gx_ = np.gradient(ndi.gaussian_filter(Hz, 2), sf.py * 1000, sf.px * 1000)
slope_sem = np.degrees(np.arctan(np.hypot(gx_, gy_)))
slopeb = ndi.gaussian_filter(np.where(in_afm, slope_sem, 0), epx / sf.px / 2.0)
fcu_s = ndi.uniform_filter(fcu, 3)


def ncc_scan(fixed_sem, moving_eds, valid_sem, exclude_um=None, grid=np.arange(-8, 8.01, 0.1)):
    """NCC of an EDS-grid image against a SEM-grid image vs translation; optional pit exclusion disc."""
    out = np.full((len(grid), len(grid)), np.nan)
    for i, dy in enumerate(grid):
        for j, dx in enumerate(grid):
            X, Y = EX0 + dx, EY0 + dy
            c, r = sf.to_pix(X, Y)
            ok = (c >= 0) & (c <= SH[1] - 1) & (r >= 0) & (r <= SH[0] - 1)
            if exclude_um is not None:
                ok &= np.hypot(X - PX, Y - PY) > exclude_um
            if ok.sum() < 300:
                continue
            ci, ri = np.clip(np.rint(c), 0, SH[1] - 1).astype(int), np.clip(np.rint(r), 0, SH[0] - 1).astype(int)
            ok &= valid_sem[ri, ci]
            v = fixed_sem[ri, ci]
            out[i, j] = np.corrcoef(v[ok], moving_eds[ok])[0, 1]
    k = np.nanargmax(np.abs(out))
    i, j = np.unravel_index(k, out.shape)
    pk = out[i, j]
    near = np.abs(out) > abs(pk) - 0.02 * abs(pk)
    yy, xx = np.nonzero(near)
    # second-best separated peak (uniqueness)
    sep = np.hypot(grid[xx] - grid[j], grid[yy] - grid[i]) > 1.5
    return {"shift_xy_um": [float(grid[j]), float(grid[i])], "peak_ncc": float(pk),
            "halfwidth_um": [float(np.ptp(grid[xx[~sep]]) / 2 + 0.05), float(np.ptp(grid[yy[~sep]]) / 2 + 0.05)],
            "secondary_peak_within_2pct": bool(sep.any()), "map": out}


EXCL = 6.5  # µm: pit half-length (3.4) + 3 µm
reg_variants = {
    "A_total_counts_vs_BSD_sum_pit_included (previous)": ncc_scan(Sb, tot, vb),
    "B_total_counts_vs_BSD_sum_pit_excluded": ncc_scan(Sb, tot, vb, EXCL),
    "C_Cu_fraction_vs_BSD_composition_pit_excluded": ncc_scan(compb, fcu_s, vb, EXCL),
    "D_total_counts_vs_AFM_slope_pit_excluded": ncc_scan(slopeb, tot, in_afm, EXCL),
    "E_soft_over_hard_ratio_vs_AFM_slope_pit_excluded": ncc_scan(
        slopeb, ndi.uniform_filter(np.log(cube[..., (Ek > 0.8) & (Ek < 3.0)].sum(-1) + 1) - np.log(cube[..., (Ek > 6.5) & (Ek < 10.0)].sum(-1) + 1), 3),
        in_afm, EXCL),
}
for k, v in reg_variants.items():
    log("EDS reg", k, v["shift_xy_um"], round(v["peak_ncc"], 3), v["halfwidth_um"], v["secondary_peak_within_2pct"])
# The composition match (C) is the only strong pit-free anchor, but alpha/beta boundaries in this field
# are nearly parallel, so its NCC has a long valley: it fixes the shift across the boundaries well and
# along them poorly.  Characterise that with the principal axes of the NCC basin.
g_ = np.arange(-8, 8.01, 0.1)
Cm = reg_variants["C_Cu_fraction_vs_BSD_composition_pit_excluded"]["map"]
pk = np.nanmin(Cm)
basin = Cm < pk + 0.02 * abs(pk)            # within 2 % of the peak |NCC|
yy_, xx_ = np.nonzero(basin)
pts = np.c_[g_[xx_], g_[yy_]]
w_ = (-(Cm[basin]) - (-pk - 0.02 * abs(pk)))
cen = np.array(reg_variants["C_Cu_fraction_vs_BSD_composition_pit_excluded"]["shift_xy_um"])
cov = np.cov((pts - cen).T, aweights=w_ + 1e-9)
evals, evecs = np.linalg.eigh(cov)
along = evecs[:, 1]; across = evecs[:, 0]
half_along = float(np.ptp((pts - cen) @ along) / 2); half_across = float(np.ptp((pts - cen) @ across) / 2)
SHIFT = cen.copy()
# where the old pit-anchored ridge (A) crosses the composition valley (sensitivity case, uses the pit)
Am = reg_variants["A_total_counts_vs_BSD_sum_pit_included (previous)"]["map"]
tline = np.arange(-4, 4.01, 0.05)
best_t, best_v = 0.0, -np.inf
for t_ in tline:
    q = cen + t_ * along
    j_, i_ = np.argmin(np.abs(g_ - q[0])), np.argmin(np.abs(g_ - q[1]))
    if Am[i_, j_] > best_v:
        best_v, best_t = Am[i_, j_], t_
A_on_C = cen + best_t * along
prev = np.array(reg_variants["A_total_counts_vs_BSD_sum_pit_included (previous)"]["shift_xy_um"])
J["eds_registration"] = {
    "variants": {k: {kk: vv for kk, vv in v.items() if kk != "map"} for k, v in reg_variants.items()},
    "primary": "C (Cu fraction vs BSD composition, 6.5 µm disc around the pit excluded)",
    "shift_xy_um": SHIFT.tolist(),
    "valley_direction_unit_xy": along.tolist(),
    "halfwidth_along_boundaries_um": half_along, "halfwidth_across_boundaries_um": half_across,
    "A_ridge_meets_C_valley_xy_um (sensitivity; uses the pit)": A_on_C.tolist(),
    "previous_shift_xy_um": prev.tolist(),
    "previous_offset_across_boundaries_um": float((prev - cen) @ across),
    "previous_offset_along_boundaries_um": float((prev - cen) @ along),
    "note": "B and D (total counts vs BSD sum / AFM slope without the pit) have no reliable peak (|NCC| ~0.2); "
            "only phase boundaries anchor the EDS map once the pit is removed."}
log("EDS registration primary", SHIFT, "along/across half-width", round(half_along, 2), round(half_across, 2),
    "A on C", A_on_C.round(2), "previous offset across", round(J["eds_registration"]["previous_offset_across_boundaries_um"], 2))
EX, EY = EX0 + SHIFT[0], EY0 + SHIFT[1]
fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, (k, v) in zip(ax, reg_variants.items()):
    g = np.arange(-8, 8.01, 0.1)
    im = a.imshow(v["map"], extent=[g[0], g[-1], g[-1], g[0]], cmap="viridis")
    a.plot(*v["shift_xy_um"], "r+", ms=12)
    a.set_title(k.replace("_", " "), fontsize=7)
    a.set_xlabel("dx (µm)"); a.set_ylabel("dy (µm)")
    plt.colorbar(im, ax=a, fraction=0.046)
fig.suptitle("EDS→SEM translation search (NCC); red + = peak.  B–D never see the pit.", fontsize=9)
save(fig, OUT / "B01_eds_registration_without_pit.png", dpi=300)

# =========================================================== 2. AFM-defined masks, frozen before chemistry
noise_nm = float(np.nanstd((H - Hret)[in_afm]) / np.sqrt(2))
rr, cc = np.mgrid[0:SH[0], 0:SH[1]]
dist_c = np.hypot((cc - pc_) * sf.px, (rr - pr_) * sf.py)
ann = in_afm & (dist_c > 4.5) & (dist_c < 7.0)
A = np.c_[cc[ann], rr[ann], np.ones(ann.sum())]
coef = np.linalg.lstsq(A, H[ann], rcond=None)[0]
for _ in range(3):  # robust re-fit (drop other features)
    res = H[ann] - A @ coef
    keep = np.abs(res) < 3 * 1.4826 * np.median(np.abs(res - np.median(res)))
    coef = np.linalg.lstsq(A[keep], H[ann][keep], rcond=None)[0]
plane = coef[0] * cc + coef[1] * rr + coef[2]
depth = np.where(in_afm, plane - H, np.nan)
depth_r = np.where(in_afm, plane - Hret, np.nan)
# threshold from the surrounding surface: 5.5 x robust relief s.d. (polishing relief, not noise, limits it)
_v = depth[ann]
relief_sd = float(1.4826 * np.median(np.abs(_v - np.median(_v))))
T_nm = float(np.ceil(max(5 * noise_nm, 5.5 * relief_sd)))
T_SENS = {"low (p99 of surroundings)": float(np.percentile(_v, 99)), "high": 100.0}


def pit_from(depth_map, thr):
    m = np.nan_to_num(depth_map) > thr
    lab = measure.label(m)
    cand = np.where(dist_c < 4.0, np.nan_to_num(depth_map), -np.inf)
    seed = np.unravel_index(np.argmax(cand), cand.shape)
    out = lab == lab[seed]
    return ndi.binary_fill_holes(out)


pit = pit_from(depth, T_nm)
pit_ret = pit_from(depth_r, T_nm)
dmax = float(np.percentile(depth[pit], 99))
floor = pit & (depth >= 0.5 * dmax)
wall = pit & ~floor
dout = ndi.distance_transform_edt(~pit, sampling=(sf.py, sf.px))
rim = (dout > 0) & (dout <= 0.5) & in_afm
near = (dout > 0.5) & (dout <= BUFFER_UM) & in_afm
ring_conv = (dout > BUFFER_UM) & (dout <= 3.0) & in_afm
buffer_ = dout <= BUFFER_UM
# geometry descriptors
rp = measure.regionprops(pit.astype(int))[0]
slope_in = slope_sem[pit]
geom = {"area_um2": float(pit.sum() * sf.px * sf.py), "length_um": float(rp.major_axis_length * sf.px),
        "width_um": float(rp.minor_axis_length * sf.px), "orientation_deg": float(np.degrees(rp.orientation)),
        "depth_p99_nm": dmax, "depth_max_nm": float(np.nanmax(depth[pit])), "depth_median_nm": float(np.median(depth[pit])),
        "floor_area_um2": float(floor.sum() * sf.px * sf.py), "wall_area_um2": float(wall.sum() * sf.px * sf.py),
        "wall_slope_median_deg": float(np.median(slope_sem[wall])), "wall_slope_p90_deg": float(np.percentile(slope_sem[wall], 90)),
        "threshold_nm": T_nm, "afm_noise_nm (trace-retrace / sqrt2)": noise_nm, "surrounding_relief_robust_sd_nm": relief_sd,
        "touches_afm_coverage_edge": bool((pit & ndi.binary_dilation(~in_afm, iterations=3)).any()),
        "IoU_trace_vs_retrace_mask": float((pit & pit_ret).sum() / (pit | pit_ret).sum())}
# BSD-calibrated height (run_brass cache) as an independent second mask
t2 = np.load(Path(__file__).parent / "results" / "brass" / "cache_t2.npz")
hcal = t2["hcal"] * 1000.0
okc = np.isfinite(hcal)
Ab = np.c_[cc[ann & okc], rr[ann & okc], np.ones((ann & okc).sum())]
cb = np.linalg.lstsq(Ab, hcal[ann & okc], rcond=None)[0]
depth_bsd = np.where(okc, cb[0] * cc + cb[1] * rr + cb[2] - hcal, np.nan)
pit_bsd = pit_from(depth_bsd, T_nm)
geom["IoU_AFM_vs_BSD_calibrated_mask"] = float((pit & pit_bsd).sum() / (pit | pit_bsd).sum())
geom["BSD_mask_depth_p99_nm"] = float(np.percentile(depth_bsd[pit_bsd], 99))
J["pit_geometry_AFM"] = geom
pit_T = {k: pit_from(depth, v) for k, v in T_SENS.items()}
geom["threshold_sensitivity_area_um2"] = {f"{k} ({v:.0f} nm)": float(pit_T[k].sum() * sf.px * sf.py) for k, v in T_SENS.items()}
masks = {"pit_T_low": pit_T["low (p99 of surroundings)"], "pit_T_high": pit_T["high"], "pit": pit, "floor": floor, "wall": wall, "rim": rim, "near": near, "ring_conv": ring_conv,
         "buffer": buffer_, "pit_bsd": pit_bsd, "pit_retrace": pit_ret}
digest = sha([masks[k] for k in sorted(masks)])
np.savez_compressed(OUT / "frozen_masks.npz", **masks, depth_nm=depth, eds_shift_um=SHIFT)
dump_json({"sha256_of_masks": digest, "frozen_at_unix": time.time(), "eds_shift_um": SHIFT.tolist(),
           "sources": "AFM trace height only (pit, floor, wall, rim, rings); BSD-calibrated height (pit_bsd); "
                      "no EDS value was read to define any of them", "geometry": geom},
          OUT / "frozen_masks_manifest.json")
J["frozen_masks_sha256"] = digest
log("masks frozen", digest[:12], {k: round(v, 3) if isinstance(v, float) else v for k, v in geom.items()})

# figure: masks and registered comparison
win = (slice(int(pr_ - 180), int(pr_ + 180)), slice(int(pc_ - 180), int(pc_ + 180)))
ext = [0, 360 * sf.px, 360 * sf.py, 0]
fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
ax[0].imshow(d["se"][win], cmap="gray", extent=ext); ax[0].set_title("SE", fontsize=9)
ax[1].imshow(Sfix[win], cmap="gray", extent=ext); ax[1].set_title("BSD sum", fontsize=9)
im = ax[2].imshow(-depth[win], cmap="cividis", extent=ext, vmin=-dmax, vmax=40); ax[2].set_title("AFM height rel. local plane (nm)", fontsize=9)
plt.colorbar(im, ax=ax[2], fraction=0.046)
lab_img = np.zeros(SH, int)
for i_, k in enumerate(["ring_conv", "near", "rim", "wall", "floor"], 1):
    lab_img[masks[k]] = i_
cmap = plt.matplotlib.colors.ListedColormap(["white", "#cfe8cf", "#f2e3b3", "#f6b26b", "#c27ba0", "#674ea7"])
ax[3].imshow(lab_img[win], cmap=cmap, vmin=0, vmax=5, extent=ext, interpolation="nearest")
ax[3].contour(pit_bsd[win], [0.5], colors="k", linewidths=0.8, linestyles="--", extent=[0, ext[1], 0, ext[2]], origin="upper")
ax[3].set_title(f"Frozen masks (AFM, T={T_nm:.0f} nm): core ≥50% depth / flank / rim 0–0.5 µm /\n0.5–1.5 µm buffer / ring 1.5–3 µm; dashed = BSD-height mask; dots = EDS pixel centres", fontsize=7)
# EDS pixel grid over the AFM map
c_e, r_e = sf.to_pix(EX, EY)
for a in ax:
    a.set_xlabel("µm")
inw = (c_e > win[1].start) & (c_e < win[1].stop) & (r_e > win[0].start) & (r_e < win[0].stop)
for a in (ax[2], ax[3]):
    a.plot((c_e[inw] - win[1].start) * sf.px, (r_e[inw] - win[0].start) * sf.py, "k.", ms=1.5)
save(fig, OUT / "B02_registered_SE_BSD_AFM_masks.png", dpi=300)

# =========================================================== 3. native-pixel EDS (masks are frozen; chemistry starts here)
fm = np.load(OUT / "frozen_masks.npz")
assert sha([fm[k] for k in sorted(masks)]) == digest, "masks changed after freezing"
J["eds_acquisition"] = {"beam_kV": 15, "eV_per_channel": float(E[1] - E[0]), "channels": int(len(E)),
                        "dwell_s": 0.5, "live_time_s_range": [float(lt.min()), float(lt.max())],
                        "dead_time_pct_median": float(100 * (1 - np.median(lt) / 0.5)),
                        "counts_integer_valued": bool(np.all(cube == np.round(cube))),
                        "energy_calibration_from_K_lines": {k: cal[k] for k in ("offset_keV", "gain", "fwhm_MnKa_eV", "redchi2")},
                        "detector_geometry_in_metadata": "none: no take-off angle, azimuth, elevation or EDS working distance stored "
                                                         "(BSD quadrant azimuths and SEM WD 15.9 mm only)"}
rate = cube / lt[..., None]                       # counts per live second per channel
BANDS = {"C Ka win": (0.22, 0.34), "O Ka win": (0.47, 0.58), "L band (Cu+Zn L)": (0.80, 1.10), "cont 2-3 keV": (2.0, 3.0), "cont 3-4.5 keV": (3.0, 4.5),
         "cont 4.5-6 keV": (4.5, 6.0), "cont 6.5-7.6 keV": (6.5, 7.6), "cont 10.2-14 keV": (10.2, 14.0)}
band = {k: cube[..., (Ek >= a) & (Ek < b)].sum(-1) / lt for k, (a, b) in BANDS.items()}
band["K total (Cu Ka + Zn Ka fit)"] = (fit["Cu Ka"] + fit["Zn Ka"]) / lt
band["Cu Ka fit"] = fit["Cu Ka"] / lt
band["Zn Ka fit"] = fit["Zn Ka"] / lt
# peak window (|E-c| <= 1 FWHM) and its two side windows (1.5-3 FWHM) for light / trace elements:
# the ratio peak/sides is insensitive to exit-path absorption and generation (both act on peak and local continuum)
_g, _o, _f = cal.get("gain", 1.0), cal.get("offset_keV", 0.0), cal.get("fwhm_MnKa_eV", 125.0)
for _l in ["C Ka", "O Ka", "Si Ka", "Fe Ka", "Pb Ma"]:
    _c, _w = P.LINES[_l] * _g + _o, P.fwhm_kev(P.LINES[_l], _f)
    _d = np.abs(Ek - _c) / _w
    band[f"{_l} peak"] = cube[..., _d <= 1.0].sum(-1) / lt
    band[f"{_l} sides"] = cube[..., (_d >= 1.5) & (_d <= 3.0)].sum(-1) / lt
band["Cu Kb fit"] = fit["Cu Kb"] / lt
band["Zn Kb fit"] = fit["Zn Kb"] / lt
band["total"] = tot / lt
# Poisson check: adjacent-pixel differences in flat, single-phase-looking areas
disp = {}
for k, (a, b) in BANDS.items():
    c_ = cube[..., (Ek >= a) & (Ek < b)].sum(-1)
    dd = c_[:, 1:] - c_[:, :-1]
    disp[k] = float(dd.var() / (c_[:, 1:] + c_[:, :-1]).mean())
J["poisson_check_dispersion_index (1 = Poisson)"] = disp

# GMM phase threshold (as in run_brass) on the 3x3 mean
fcu3 = ndi.uniform_filter(fcu, 3)
mu3, sd3, pi3, _ = eds.gmm_1d(fcu3.ravel())
THR = float(0.5 * (mu3[0] + mu3[1]))
J["phase_model"] = {"beta_wt": float(mu3[0]), "alpha_wt": float(mu3[1]), "threshold_wt": THR, "within_phase_sd_wt": sd3.tolist()}

# convolved SEM-grid maps so registration perturbations only need re-sampling
REG_KEYS = ["pit", "floor", "wall", "rim", "near", "ring_conv", "buffer", "pit_bsd", "pit_retrace", "pit_T_low", "pit_T_high"]
valid_sem = in_afm.astype(float)


def conv_maps(sigma):
    k = P.footprint_kernel(sf.px, epx, sigma)
    out = {"_valid": ndi.convolve(valid_sem, k, mode="constant")}
    for key in REG_KEYS:
        out[key] = ndi.convolve(fm[key].astype(float) * valid_sem, k, mode="constant")
    return out


def sample(maps, X, Y):
    c, r = sf.to_pix(X, Y)
    v = ndi.map_coordinates(maps["_valid"], [r, c], order=1, cval=0.0)
    res = {}
    for key in REG_KEYS:
        m = ndi.map_coordinates(maps[key], [r, c], order=1, cval=0.0)
        res[key] = np.where(v > 0.98, m / np.maximum(v, 1e-9), np.nan)
    res["_ok"] = v > 0.98
    return res


CM = {s_: conv_maps(s_) for s_ in (0.08, SIGMA_K_UM, 0.25, 0.35)}
pur = sample(CM[SIGMA_K_UM], EX, EY)
OKE = pur["_ok"]
support = {}
for key in ["pit", "floor", "wall", "rim", "near", "ring_conv"]:
    p_ = np.nan_to_num(pur[key])
    support[key] = {"n_eds_px_purity>=0.5": int((p_ >= PURITY_MAJ).sum()), "n_eds_px_purity>=0.8": int((p_ >= PURITY_PURE).sum()),
                    "max_purity": float(p_.max()), "effective_n (sum of purity)": float(p_.sum())}
for key in ["pit", "floor", "wall", "rim"]:
    width = float(2 * ndi.distance_transform_edt(fm[key], sampling=(sf.py, sf.px)).max())
    support[key]["inscribed_width_um"] = width
    # resolved only if >=3 nearly pure pixels AND the region is wider than ~2 footprints (0.44 µm pixel + source spread)
    support[key]["resolved_at_EDS_sampling"] = bool(support[key]["n_eds_px_purity>=0.8"] >= 3 and width >= 2 * (epx + 2 * SIGMA_K_UM) / 1.5)
J["native_pixel_support"] = support
log("support", {k: (v["n_eds_px_purity>=0.5"], v["n_eds_px_purity>=0.8"], round(v["max_purity"], 2)) for k, v in support.items()})

# AFM descriptors on the EDS grid (footprint means): slope, gradient components, local high-pass relief
hp = np.where(in_afm, H - ndi.gaussian_filter(np.where(in_afm, H, np.nanmedian(H)), 2.0 / sf.px), 0)
slope_e = P.mean_on_eds(slope_sem, in_afm, sf, (EX, EY), epx, SIGMA_K_UM)
gx_e = P.mean_on_eds(gx_, in_afm, sf, (EX, EY), epx, SIGMA_K_UM)
gy_e = P.mean_on_eds(gy_, in_afm, sf, (EX, EY), epx, SIGMA_K_UM)
hp_e = P.mean_on_eds(np.abs(hp), in_afm, sf, (EX, EY), epx, SIGMA_K_UM)


def roi_stats(pp, X, Y, shift_px=(0, 0), with_spectra=False):
    """All statistics for one pit footprint (real or placebo).

    pp: purity dict (already translated for placebos). Returns measured and expected Cu
    (wt%) under several control rules, plus log band ratios vs same-phase controls.
    """
    w = np.nan_to_num(pp["pit"])
    sel = w >= PURITY_MAJ
    if sel.sum() < 3:
        return None
    buf = np.nan_to_num(pp["buffer"]) > 0.05
    known = OKE & ~buf
    # leave-self-out phase labels outside the buffer; inpainting from outside only
    sm = P.neighbour_mean(fcu, known, radius=2)
    rows, cols = np.nonzero(sel)
    r0, r1 = max(rows.min() - 12, 0), min(rows.max() + 13, NE[0])
    c0, c1 = max(cols.min() - 12, 0), min(cols.max() + 13, NE[1])
    win_ = (slice(r0, r1), slice(c0, c1))
    base = np.where(known, ndi.uniform_filter(np.where(known, fcu, 0), 3) / np.maximum(ndi.uniform_filter(known.astype(float), 3), 1e-9), np.nan)
    exp_map = P.inpaint_expected(np.nan_to_num(base, nan=np.nanmedian(base)), known & np.isfinite(base), win_)
    ww = w[sel]
    meas = float(np.sum(ww * fcu[sel]) / ww.sum())
    meas_se = float(np.sqrt(np.sum((ww * fcu_sd[sel]) ** 2)) / ww.sum())
    expd = float(np.sum(ww * exp_map[sel]) / ww.sum())
    frac_alpha_expected = float(np.sum(ww * (exp_map[sel] > THR)) / ww.sum())
    pit_phase = 1 if frac_alpha_expected >= 0.5 else 0
    # controls
    ring_ = (np.nan_to_num(pp["ring_conv"]) >= PURITY_MAJ) & known
    cy, cx = np.average(rows, weights=ww), np.average(cols, weights=ww)
    dist_px = np.hypot(er - cy, ecn - cx) * epx
    flat = (slope_e < 6) & (hp_e < 15)
    lab_lso = np.where(np.isfinite(sm), (sm > THR).astype(int), -1)
    # distance of every pixel to the nearest opposite-phase (leave-self-out) pixel
    bd = {ph: ndi.distance_transform_edt(lab_lso != 1 - ph) * epx for ph in (0, 1)}
    exp_lab = (exp_map > THR).astype(int)
    pit_bd = float(np.average(ndi.distance_transform_edt(exp_lab[win_] == pit_phase)[sel[win_]] * epx, weights=ww))
    same = known & flat & (lab_lso == pit_phase) & (dist_px > 2.0) & (dist_px < 8.0)
    tol = max(0.5, 0.5 * pit_bd)
    same_bd = same & (np.abs(bd[pit_phase] - pit_bd) <= tol)
    if same_bd.sum() < 10:
        same_bd = same
    out = {"measured_wt": meas, "measured_se_poisson": meas_se, "expected_inpaint_wt": expd,
           "delta_inpaint": meas - expd, "frac_alpha_expected": frac_alpha_expected, "pit_phase": "alpha" if pit_phase else "beta",
           "pit_boundary_distance_um": pit_bd, "n_pit_px": int(sel.sum()),
           "ring_wt": float(np.mean(fcu[ring_])) if ring_.sum() else np.nan, "n_ring": int(ring_.sum()),
           "same_phase_wt": float(np.mean(fcu[same_bd])) if same_bd.sum() else np.nan, "n_same_phase": int(same_bd.sum())}
    out["delta_ring"] = meas - out["ring_wt"]
    out["delta_same_phase"] = meas - out["same_phase_wt"]
    # band ratios vs same-phase controls (per pixel per live second)
    for k in band:
        a_ = np.sum(ww * band[k][sel]) / ww.sum()
        b_ = np.mean(band[k][same_bd])
        out["log_ratio:" + k] = float(np.log(max(a_, 1e-9) / max(b_, 1e-9)))
    out["log_ratio:L/K"] = out["log_ratio:L band (Cu+Zn L)"] - out["log_ratio:K total (Cu Ka + Zn Ka fit)"]
    out["log_ratio:cont soft/hard"] = out["log_ratio:cont 2-3 keV"] - out["log_ratio:cont 6.5-7.6 keV"]
    out["log_ratio:CuKa/ZnKa"] = out["log_ratio:Cu Ka fit"] - out["log_ratio:Zn Ka fit"]
    out["log_ratio:ZnKb/ZnKa"] = out["log_ratio:Zn Kb fit"] - out["log_ratio:Zn Ka fit"]   # absorption probe (Zn Kb above Cu K edge)
    out["log_ratio:CuKb/CuKa"] = out["log_ratio:Cu Kb fit"] - out["log_ratio:Cu Ka fit"]
    for _l in ["C Ka", "O Ka", "Si Ka", "Fe Ka", "Pb Ma"]:
        out[f"log_ratio:{_l} peak/local continuum"] = out[f"log_ratio:{_l} peak"] - out[f"log_ratio:{_l} sides"]
    if with_spectra:
        out["_sel"], out["_w"], out["_same"], out["_ring"], out["_exp_map"], out["_known"] = sel, w, same_bd, ring_, exp_map, known
    return out


real = roi_stats(pur, EX, EY, with_spectra=True)
log("real pit", {k: round(v, 3) if isinstance(v, float) else v for k, v in real.items() if not k.startswith("_")})

# ---------------------------------------------------- shape-matched placebo pits (translated footprints)
placebos = []
pk_ = {k: pur[k] for k in REG_KEYS}
for sy in range(-NE[0], NE[0]):
    for sx in range(-NE[1], NE[1]):
        if abs(sx) < 8 and abs(sy) < 8:
            continue  # overlaps the real pit / its buffer
        tp = {k: np.full(NE, np.nan) for k in REG_KEYS}
        src = (slice(max(0, -sy), NE[0] - max(0, sy)), slice(max(0, -sx), NE[1] - max(0, sx)))
        dst = (slice(max(0, sy), NE[0] - max(0, -sy)), slice(max(0, sx), NE[1] - max(0, -sx)))
        for k in REG_KEYS:
            tp[k][dst] = pk_[k][src]
        w = np.nan_to_num(tp["pit"])
        sup = w > 0.05
        if sup.sum() < 3 or not np.all(OKE[sup]):
            continue
        if sup.sum() != (np.nan_to_num(pk_["pit"]) > 0.05).sum():   # footprint cut by the field edge
            continue
        if np.nanmax(slope_e[sup]) > 12 or np.nanmax(hp_e[sup]) > 40:   # placebo must sit on flat brass
            continue
        if np.any(np.nan_to_num(pur["buffer"])[sup] > 0.05):          # must not overlap the real pit's buffer
            continue
        tp["_ok"] = OKE
        s_ = roi_stats(tp, EX, EY)
        if s_ is not None:
            s_["shift_px"] = (sx, sy)
            placebos.append(s_)
log("placebo pits", len(placebos))
# greedy set of non-overlapping placebos (effective sample size)
taken = np.zeros(NE, bool); n_indep = 0
for s_ in placebos:
    sx, sy = s_["shift_px"]
    w = np.roll(np.roll(np.nan_to_num(pur["pit"]) > 0.05, sy, 0), sx, 1)
    if not (w & taken).any():
        taken |= w; n_indep += 1


def placebo_test(key):
    v = np.array([p_[key] for p_ in placebos if np.isfinite(p_.get(key, np.nan))])
    x = real[key]
    z = (x - v.mean()) / v.std(ddof=1)
    p = (1 + np.sum(np.abs(v - v.mean()) >= abs(x - v.mean()))) / (len(v) + 1)
    return {"real": float(x), "placebo_mean": float(v.mean()), "placebo_sd": float(v.std(ddof=1)), "z": float(z),
            "p_two_sided_perm": float(p), "n_placebos": int(len(v))}


TESTS = {k: placebo_test(k) for k in ["delta_inpaint", "delta_ring", "delta_same_phase"] +
         [k for k in real if k.startswith("log_ratio:")]}
J["placebo_design"] = {"n_placebo_positions": len(placebos), "n_non_overlapping": n_indep,
                       "rule": "real pit footprint (EDS purity map) translated by whole EDS pixels onto flat brass "
                               "(footprint slope < 12 deg, |high-pass relief| < 40 nm) inside AFM coverage; every statistic recomputed "
                               "with its own buffer, inpainting and same-phase controls"}
J["real_pit"] = {k: v for k, v in real.items() if not k.startswith("_")}
J["placebo_tests"] = TESTS
log("tests", {k: (round(v["real"], 3), round(v["z"], 2), round(v["p_two_sided_perm"], 3)) for k, v in TESTS.items()})

# ---------------------------------------------------- equivalence / difference decision for Cu
d_main = TESTS["delta_inpaint"]
p_eq, ci90 = P.tost(d_main["real"] - d_main["placebo_mean"], d_main["placebo_sd"], EQUIV_MARGIN_WT)
ci95 = [d_main["real"] - d_main["placebo_mean"] - 1.96 * d_main["placebo_sd"], d_main["real"] - d_main["placebo_mean"] + 1.96 * d_main["placebo_sd"]]
J["cu_decision_primary"] = {"statistic": "pit Cu minus outside-inpainted expectation, centred on placebo mean",
                            "estimate_wt": d_main["real"] - d_main["placebo_mean"], "ci95_wt": ci95, "ci90_wt": list(ci90),
                            "tost_p_equivalence_within_margin": p_eq, "margin_wt": EQUIV_MARGIN_WT,
                            "verdict": ("equivalent within margin" if p_eq < 0.05 else
                                        "difference (CI excludes 0)" if (ci95[0] > 0 or ci95[1] < 0) else "inconclusive")}
# same question against the alpha phase (the composition the footprint actually matches)
alpha_ref = J["phase_model"]["alpha_wt"]
d_alpha = real["measured_wt"] - alpha_ref
sd_alpha = TESTS["delta_same_phase"]["placebo_sd"]
p_eq_a, ci90_a = P.tost(d_alpha, sd_alpha, EQUIV_MARGIN_WT)
J["cu_decision_vs_alpha_phase"] = {"pit_measured_wt": real["measured_wt"], "alpha_phase_wt": alpha_ref, "difference_wt": d_alpha,
                                   "sd_wt (placebo scatter of same-phase contrast)": sd_alpha, "ci90_wt": list(ci90_a),
                                   "ci95_wt": [d_alpha - 1.96 * sd_alpha, d_alpha + 1.96 * sd_alpha],
                                   "tost_p": p_eq_a, "margin_wt": EQUIV_MARGIN_WT,
                                   "verdict": "equivalent within margin" if p_eq_a < 0.05 else
                                              ("difference" if abs(d_alpha) > 1.96 * sd_alpha else "no detectable difference, equivalence NOT shown (insufficient precision)")}
log("Cu decision", J["cu_decision_primary"], "\n vs alpha", J["cu_decision_vs_alpha_phase"])

# =========================================================== 4. independent check of the phase around the pit (BSD composition, SEM grid)
# map EDS Cu onto SEM grid for CALIBRATION ONLY (flat pixels far from the pit), then use BSD at 28 nm resolution
X_, Y_ = sf.to_world(cc, rr)
ce_, re_ = ef.to_pix(X_ - SHIFT[0], Y_ - SHIFT[1])
fcu3_sem = ndi.map_coordinates(fcu3, [re_, ce_], order=1, cval=np.nan)
compS = ndi.gaussian_filter(np.where(vb, comp, np.nanmedian(comp)), 0.25 / sf.px)
calib = vb & in_afm & (slope_sem < 4) & (dist_c > 7.0) & np.isfinite(fcu3_sem)
cb_ = np.polyfit(compS[calib], fcu3_sem[calib], 1)
r_cal = float(np.corrcoef(compS[calib], fcu3_sem[calib])[0, 1])
bsd_cu = np.polyval(cb_, compS)                               # BSD-predicted Cu wt% (coarse calibration)
flat_near = (fm["near"] | fm["rim"]) & (slope_sem < 4)
core_flat = fm["floor"] & (slope_sem < 4)
side = {}
for nm_, msk in [("rim+near band (0-1.5 µm), flat pixels", flat_near), ("ring 1.5-3 µm", fm["ring_conv"] & (slope_sem < 4)),
                  ("pit core, flat pixels (TOPOGRAPHY-CONFOUNDED: 0.2-0.4 µm deep)", core_flat)]:
    v_ = bsd_cu[msk]
    side[nm_] = {"bsd_predicted_Cu_median_wt": float(np.median(v_)), "fraction_alpha_by_BSD": float(np.mean(v_ > THR)),
                 "n_sem_px": int(msk.sum())}
J["bsd_phase_check"] = {"calibration_r_BSDcomp_vs_EDS_Cu (far from pit)": r_cal, "slope_offset": cb_.tolist(), "surroundings": side,
                        "note": "BSD composition is topography-confounded inside the pit, so only flat surroundings are used."}
log("BSD phase check", r_cal, side)

# =========================================================== 5. registration / footprint perturbations
def stat_at(X, Y, sigma=SIGMA_K_UM):
    pp = sample(CM[sigma], X, Y)
    s_ = roi_stats(pp, X, Y)
    return s_


steps = np.array([-2, -1, -0.5, 0, 0.5, 1, 2]) * epx
HEATK = ["delta_inpaint", "delta_same_phase", "delta_ring", "log_ratio:CuKa/ZnKa", "log_ratio:L/K", "log_ratio:O Ka peak/local continuum",
         "frac_alpha_expected", "measured_wt"]
heat = {k: np.full((7, 7), np.nan) for k in HEATK}
for i, dy in enumerate(steps):
    for j, dx in enumerate(steps):
        s_ = stat_at(EX + dx, EY + dy)
        if s_ is None:
            continue
        for k in heat:
            heat[k][i, j] = s_[k]
log("translation grid done")
xc, yc = EX.mean(), EY.mean()
other = []
for nm_, X, Y, sg in ([("scale %+.1f%%" % (100 * (f - 1)), xc + (EX - xc) * f, yc + (EY - yc) * f, SIGMA_K_UM) for f in (0.99, 0.995, 1.005, 1.01)] +
                      [("rotation %+.1f deg" % a, xc + np.cos(np.radians(a)) * (EX - xc) - np.sin(np.radians(a)) * (EY - yc),
                        yc + np.sin(np.radians(a)) * (EX - xc) + np.cos(np.radians(a)) * (EY - yc), SIGMA_K_UM) for a in (-1, -0.5, 0.5, 1)] +
                      [("source sigma %.2f um" % sg, EX, EY, sg) for sg in (0.08, 0.25, 0.35)] +
                      [("along boundaries %+.1f um" % t_, EX0 + SHIFT[0] + t_ * along[0], EY0 + SHIFT[1] + t_ * along[1], SIGMA_K_UM) for t_ in (-1.9, -1.0, 1.0, 1.9)] +
                      [("A-ridge meets C-valley (uses pit)", EX0 + A_on_C[0], EY0 + A_on_C[1], SIGMA_K_UM),
                       ("previous registration (4.3, 1.6)", EX0 + prev[0], EY0 + prev[1], SIGMA_K_UM)]):
    s_ = stat_at(X, Y, sg)
    if s_ is None:
        continue
    other.append({"perturbation": nm_, **{k: s_[k] for k in ["delta_inpaint", "delta_same_phase", "delta_ring", "measured_wt", "expected_inpaint_wt",
                                                              "frac_alpha_expected", "pit_boundary_distance_um", "log_ratio:CuKa/ZnKa", "log_ratio:L/K",
                                                              "log_ratio:ZnKb/ZnKa", "log_ratio:O Ka peak/local continuum", "n_pit_px"]}})
sdp = TESTS["delta_inpaint"]["placebo_sd"]
mp = TESTS["delta_inpaint"]["placebo_mean"]
J["perturbations"] = {"translation_grid_um": steps.tolist(), **{f"heat_{k}": heat[k].tolist() for k in HEATK}, "other": other,
                      "fraction_of_translations_with_z>2 (inpaint)": float(np.nanmean((heat["delta_inpaint"] - mp) / sdp > 2)),
                      "range_delta_inpaint_wt": [float(np.nanmin(heat["delta_inpaint"])), float(np.nanmax(heat["delta_inpaint"]))]}
with open(OUT / "perturbations.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.DictWriter(f_, fieldnames=list(other[0].keys()))
    w_.writeheader(); w_.writerows(other)
log("perturbations", J["perturbations"]["range_delta_inpaint_wt"], J["perturbations"]["fraction_of_translations_with_z>2 (inpaint)"])
for o_ in other:
    log("   ", o_["perturbation"], round(o_["delta_inpaint"], 2), round(o_["delta_same_phase"], 2), round(o_["frac_alpha_expected"], 2), round(o_["log_ratio:CuKa/ZnKa"], 3))

# =========================================================== 6. slope vs X-ray yield across the field (detector azimuth from data)
fld = OKE & (np.nan_to_num(pur["buffer"]) < 0.05) & np.isfinite(gx_e)
Lk = np.log(np.maximum(band["L band (Cu+Zn L)"], 1e-6) / np.maximum(band["K total (Cu Ka + Zn Ka fit)"], 1e-6))
SHc = np.log(np.maximum(band["cont 2-3 keV"], 1e-6) / np.maximum(band["cont 6.5-7.6 keV"], 1e-6))
Tl = np.log(np.maximum(band["total"], 1e-6))
Xd = np.c_[np.ones(fld.sum()), fcu[fld] - fcu[fld].mean(), gx_e[fld], gy_e[fld], slope_e[fld]]
blk = (er[fld] // 6) * 100 + (ecn[fld] // 6)
ub = np.unique(blk)
slope_res = {}
for nm_, y_ in [("log(L/K)", Lk), ("log(cont 2-3 / 6.5-7.6 keV)", SHc), ("log(total rate)", Tl)]:
    yv = y_[fld]
    b = np.linalg.lstsq(Xd, yv, rcond=None)[0]
    bs = []
    for _ in range(400):
        pick = RNG.choice(ub, len(ub))
        idx = np.concatenate([np.nonzero(blk == u)[0] for u in pick])
        bs.append(np.linalg.lstsq(Xd[idx], yv[idx], rcond=None)[0])
    bs = np.array(bs)
    az = np.degrees(np.arctan2(-bs[:, 3], -bs[:, 2])) % 360
    azc = (np.degrees(np.arctan2(-b[3], -b[2])) % 360)
    dev = (az - azc + 180) % 360 - 180
    slope_res[nm_] = {"coef_fcu_per_wt": float(b[1]), "coef_gx": float(b[2]), "coef_gy": float(b[3]), "coef_slope_per_deg": float(b[4]),
                      "ci95_gx": np.percentile(bs[:, 2], [2.5, 97.5]).tolist(), "ci95_gy": np.percentile(bs[:, 3], [2.5, 97.5]).tolist(),
                      "ci95_slope": np.percentile(bs[:, 4], [2.5, 97.5]).tolist(),
                      "facing_azimuth_deg": float(azc), "facing_azimuth_ci95_halfwidth_deg": float(np.percentile(np.abs(dev), 95)),
                      "gradient_significant": bool(np.hypot(*np.percentile(np.abs(bs[:, 2:4]), 5, axis=0)) > 0 and
                                                   (np.sign(np.percentile(bs[:, 2], 2.5)) == np.sign(np.percentile(bs[:, 2], 97.5)) or
                                                    np.sign(np.percentile(bs[:, 3], 2.5)) == np.sign(np.percentile(bs[:, 3], 97.5))))}
J["slope_vs_xray_yield"] = {"n_eds_px": int(fld.sum()), "block_bootstrap": "6x6 EDS-pixel blocks, 400 resamples", "models": slope_res,
                            "convention": "azimuth in stage x-y (x = +column, y = +row); a facet whose downhill normal points to azimuth phi "
                                          "is predicted to give more soft X-rays if the detector lies at phi"}
log("slope vs yield", {k: (round(v["coef_gx"], 3), round(v["coef_gy"], 3), round(v["facing_azimuth_deg"]), v["gradient_significant"]) for k, v in slope_res.items()})

# =========================================================== 7. exit-path absorption: ray trace through the AFM surface
import xraylib as xrl  # noqa: E402
RHO_BRASS = 8.5
comp_formula = "Cu62Zn38"
ENER = {"Cu Ka": (8.046, 8.979), "Zn Ka": (8.637, 9.659), "Cu Kb": (8.905, 8.979), "Zn Kb": (9.572, 9.659),
        "L band": (0.95, 0.933), "O Ka": (0.525, 0.532), "C Ka": (0.277, 0.284),
        "cont 2-3": (2.5, 2.5), "cont 3-4.5": (3.75, 3.75), "cont 4.5-6": (5.25, 5.25), "cont 6.5-7.6": (7.05, 7.05), "cont 10.2-14": (12.1, 12.1)}
MU = {k: float(xrl.CS_Total_CP(comp_formula, e)) for k, (e, _) in ENER.items()}
A_br, Z_br = 0.62 * 63.546 + 0.38 * 65.38, 0.62 * 29 + 0.38 * 30
RX = {k: max(P.kanaya_okayama_um(15.0, A_br, Z_br, RHO_BRASS, ec), 0.05) for k, (_, ec) in ENER.items()}
J["absorption_inputs"] = {"mu_rho_cm2_per_g (xraylib CS_Total_CP, Cu62Zn38)": MU, "generation_range_um (Kanaya-Okayama, Ec)": RX,
                          "density_g_cm3": RHO_BRASS,
                          "attenuation_length_um": {k: float(1e4 / (v * RHO_BRASS)) for k, v in MU.items()},
                          "status": "detector azimuth / take-off NOT in metadata: scanned 0-345 deg x 10-50 deg (assumed ranges)"}
pr0, pc0 = np.average(np.nonzero(fm["pit"]), axis=1)
half = int(7.0 / sf.px)
wy = slice(max(int(pr0) - half, 0), min(int(pr0) + half, H.shape[0])); wx = slice(max(int(pc0) - half, 0), min(int(pc0) + half, H.shape[1]))
J["absorption_inputs"]["trace_window_px_rows_cols"] = [wy.start, wy.stop, wx.start, wx.stop]
Hwin = (H[wy, wx] / 1000.0)
okw = np.isfinite(Hwin)
Hwin = np.where(okw, Hwin, np.nanmedian(Hwin))
Hwin = ndi.gaussian_filter(Hwin, 1.0)
SUB = 5
prc = np.array([(r_, c_) for r_ in range(0, Hwin.shape[0], SUB) for c_ in range(0, Hwin.shape[1], SUB)])
ZS = np.linspace(0.02, 1.0, 14)
WZ = {}
for k in ENER:
    R_ = RX[k]
    w = np.where(ZS <= R_, np.exp(-((ZS - 0.25 * R_) / (0.45 * R_)) ** 2), 0.0)
    if w.sum() == 0:
        w[0] = 1
    WZ[k] = w / w.sum()


def trace(az, to):
    psi, phi = np.radians(to), np.radians(az)
    dxu, dyu, dzu = np.cos(psi) * np.cos(phi), np.cos(psi) * np.sin(phi), np.sin(psi)
    s = (np.arange(100) + 0.5) * 0.04
    r0 = prc[:, 0].astype(float); c0 = prc[:, 1].astype(float)
    h0 = Hwin[prc[:, 0], prc[:, 1]]
    rr_ = r0[:, None] + dyu * s[None, :] / sf.py
    cc_ = c0[:, None] + dxu * s[None, :] / sf.px
    ins = (rr_ >= 0) & (rr_ <= Hwin.shape[0] - 1) & (cc_ >= 0) & (cc_ <= Hwin.shape[1] - 1)
    hs = np.where(ins, Hwin[np.clip(np.rint(rr_), 0, Hwin.shape[0] - 1).astype(int), np.clip(np.rint(cc_), 0, Hwin.shape[1] - 1).astype(int)],
                  np.median(Hwin))
    L = np.stack([((h0 - z)[:, None] + dzu * s[None, :] < hs).sum(1) * 0.04 for z in ZS], 1)
    flat = ZS[None, :] / np.sin(psi)
    out = {}
    for k in ENER:
        mu = MU[k] * RHO_BRASS * 1e-4
        out[k] = (np.exp(-mu * L) * WZ[k]).sum(1) / (np.exp(-mu * flat) * WZ[k]).sum(1)
    return out


# EDS pixel centres inside the window -> coarse-grid footprint average of T
ce_w, re_w = sf.to_pix(EX, EY)
ce_w, re_w = (ce_w - wx.start) / SUB, (re_w - wy.start) / SUB
nyc, nxc = int(np.ceil(Hwin.shape[0] / SUB)), int(np.ceil(Hwin.shape[1] / SUB))
kc = P.footprint_kernel(sf.px * SUB, epx, SIGMA_K_UM)
selp = real["_sel"]; wpit = real["_w"]
AZ = np.arange(0, 360, 15); TO = np.array([10, 15, 20, 30, 40, 50])
PRED = {}
for az in AZ:
    for to in TO:
        T_ = trace(az, to)
        pred = {}
        for k in ENER:
            Tm = ndi.convolve(T_[k].reshape(nyc, nxc), kc, mode="nearest")
            Te = ndi.map_coordinates(Tm, [re_w, ce_w], order=1, cval=1.0)
            pred[k] = float(np.sum(wpit[selp] * Te[selp]) / wpit[selp].sum())
        PRED[(az, to)] = pred
log("ray trace done", len(PRED))

# observables (pit vs same-phase controls, centred on the placebo mean) with placebo scatter as the noise model.
# A reduced, physically distinct set: intensities carry the generation factor g, ratios do not.
OBS = {"hard continuum 10.2-14 keV": "log_ratio:cont 10.2-14 keV", "K total": "log_ratio:K total (Cu Ka + Zn Ka fit)",
       "Cu Ka / Zn Ka": "log_ratio:CuKa/ZnKa", "Zn Kb / Zn Ka": "log_ratio:ZnKb/ZnKa",
       "continuum 2-3 / 6.5-7.6 keV": "log_ratio:cont soft/hard", "L band / K": "log_ratio:L/K",
       "O Ka peak / local continuum": "log_ratio:O Ka peak/local continuum",
       "C Ka peak / local continuum": "log_ratio:C Ka peak/local continuum"}
INTENS = {"hard continuum 10.2-14 keV", "K total"}
okeys = list(OBS)
o_real = np.array([real[OBS[k]] for k in okeys])
PL = np.array([[p_[OBS[k]] for k in okeys] for p_ in placebos])
PL = PL[np.all(np.isfinite(PL), 1)]
o_c = o_real - PL.mean(0)
sd_pl = PL.std(0, ddof=1)
Cov_full = np.cov(PL.T)
# alpha-phase hypothesis: the composition change if the footprint were alpha instead of beta (no free parameter)
DELTA_ALPHA = float(np.log(J["phase_model"]["alpha_wt"] / (100 - J["phase_model"]["alpha_wt"])) -
                    np.log(J["phase_model"]["beta_wt"] / (100 - J["phase_model"]["beta_wt"])))


WCU = float(fit["Cu Ka"][real["_same"]].sum() / (fit["Cu Ka"][real["_same"]].sum() + fit["Zn Ka"][real["_same"]].sum()))


def predict(pr, g=0.0, delta=0.0, light=0.0):
    lt_ = {k: np.log(max(v, 1e-9)) for k, v in pr.items()}
    kt = np.log(WCU * np.exp(lt_["Cu Ka"]) + (1 - WCU) * np.exp(lt_["Zn Ka"]))
    m = {"hard continuum 10.2-14 keV": lt_["cont 10.2-14"] + g, "K total": kt + g,
         "Cu Ka / Zn Ka": lt_["Cu Ka"] - lt_["Zn Ka"] + delta, "Zn Kb / Zn Ka": lt_["Zn Kb"] - lt_["Zn Ka"],
         "continuum 2-3 / 6.5-7.6 keV": lt_["cont 2-3"] - lt_["cont 6.5-7.6"], "L band / K": lt_["L band"] - kt,
         "O Ka peak / local continuum": light, "C Ka peak / local continuum": 0.0}
    return np.array([m[k] for k in okeys])


def fit_model(pr, free, fixed_delta=0.0, cov=None):
    """Weighted least squares for the linear parameters in ``free`` (subset of g, delta, light)."""
    Wi = np.linalg.inv(cov) if cov is not None else np.diag(1 / sd_pl ** 2)
    base = predict(pr, delta=fixed_delta)
    cols = {"g": np.array([k in INTENS for k in okeys], float), "delta": np.array([k == "Cu Ka / Zn Ka" for k in okeys], float),
            "light": np.array([k == "O Ka peak / local continuum" for k in okeys], float)}
    if free:
        Xm = np.stack([cols[f] for f in free], 1)
        beta = np.linalg.solve(Xm.T @ Wi @ Xm, Xm.T @ Wi @ (o_c - base))
        v_ = base + Xm @ beta
    else:
        beta, v_ = np.array([]), base
    r = o_c - v_
    return float(r @ Wi @ r), dict(zip(free, beta.tolist())), v_


flatT = {k: 1.0 for k in ENER}
SPEC = [("M0 no difference", False, [], 0.0, "-"),
        ("M1 generation only", False, ["g"], 0.0, "-"),
        ("M2 geometry only: exit-path absorption + generation (H1)", True, ["g"], 0.0, "H1"),
        ("M3 chemistry only: free Cu/Zn shift + generation (H2)", False, ["g", "delta"], 0.0, "H2"),
        ("M4 alpha-phase footprint (fixed alpha-beta shift) + geometry (H4)", True, ["g"], DELTA_ALPHA, "H4"),
        ("M5 free Cu/Zn shift + geometry (H5: H1+H2/H4)", True, ["g", "delta"], 0.0, "H5"),
        ("M6 free Cu/Zn shift + geometry + O-bearing surface film (H5 incl. H3)", True, ["g", "delta", "light"], 0.0, "H3/H5"),
        ("M7 alpha-phase footprint + geometry + O-bearing surface film (H4+H3)", True, ["g", "light"], DELTA_ALPHA, "H4+H3")]
models, preds = {}, {}
for nm_, geo, free, fd, hyp in SPEC:
    for cv_name, cv in (("diag", None), ("full", Cov_full)):
        best_ = (np.inf, None, None, None)
        grid_ = AZ_TO = list(PRED) if geo else [None]
        for key in grid_:
            pr = PRED[key] if geo else flatT
            c_, par, v_ = fit_model(pr, free, fd, cv)
            if c_ < best_[0]:
                best_ = (c_, par, v_, key)
        k_ = len(free) + (2 if geo else 0)
        ent = models.setdefault(nm_, {"hypothesis": hyp, "k": k_})
        ent[f"chi2_{cv_name}"] = best_[0]
        ent[f"params_{cv_name}"] = best_[1]
        if geo:
            ent[f"best_azimuth_takeoff_deg_{cv_name}"] = list(best_[3])
        if cv_name == "diag":
            preds[nm_] = best_[2]
nobs = len(okeys)
for cv_name in ("diag", "full"):
    amin = min(m[f"chi2_{cv_name}"] + 2 * m["k"] for m in models.values())
    ws = {}
    for nm_, m in models.items():
        m[f"AIC_{cv_name}"] = m[f"chi2_{cv_name}"] + 2 * m["k"]
        m[f"dAIC_{cv_name}"] = m[f"AIC_{cv_name}"] - amin
        ws[nm_] = np.exp(-0.5 * m[f"dAIC_{cv_name}"])
    tot_w = sum(ws.values())
    for nm_ in models:
        models[nm_][f"akaike_weight_{cv_name}"] = float(ws[nm_] / tot_w)
# chi2 surface of the geometry model over (azimuth, take-off): which detector positions are compatible?
chi_geo = np.array([[fit_model(PRED[(az, to)], ["g", "delta"])[0] for to in TO] for az in AZ])
J["model_comparison"] = {"observables": okeys, "observed_log_ratio_centred": dict(zip(okeys, o_c.tolist())),
                         "placebo_sd": dict(zip(okeys, sd_pl.tolist())), "n_observables": nobs,
                         "alpha_minus_beta_log_CuZn_ratio": DELTA_ALPHA, "models": models,
                         "predictions_diag": {k: dict(zip(okeys, v.tolist())) for k, v in preds.items()},
                         "noise_model": "primary: independent placebo s.d. per observable; sensitivity: full placebo covariance",
                         "geometry_chi2_surface_M5": {"azimuth_deg": AZ.tolist(), "takeoff_deg": TO.tolist(), "chi2": chi_geo.tolist()},
                         "absorption_only_CuKa_over_ZnKa_log_range": [
                             float(min(np.log(PRED[k]["Cu Ka"]) - np.log(PRED[k]["Zn Ka"]) for k in PRED)),
                             float(max(np.log(PRED[k]["Cu Ka"]) - np.log(PRED[k]["Zn Ka"]) for k in PRED))],
                         "absorption_only_soft_over_hard_log_range": [
                             float(min(np.log(PRED[k]["cont 2-3"]) - np.log(PRED[k]["cont 6.5-7.6"]) for k in PRED)),
                             float(max(np.log(PRED[k]["cont 2-3"]) - np.log(PRED[k]["cont 6.5-7.6"]) for k in PRED))],
                         "absorption_only_LK_log_range": [
                             float(min(np.log(PRED[k]["L band"]) - np.log(0.5 * PRED[k]["Cu Ka"] + 0.5 * PRED[k]["Zn Ka"]) for k in PRED)),
                             float(max(np.log(PRED[k]["L band"]) - np.log(0.5 * PRED[k]["Cu Ka"] + 0.5 * PRED[k]["Zn Ka"]) for k in PRED))]}
log("models", {k: (round(v["chi2_diag"], 1), round(v["dAIC_diag"], 1), round(v["chi2_full"], 1), round(v["dAIC_full"], 1), v["params_diag"],
                   v.get("best_azimuth_takeoff_deg_diag")) for k, v in models.items()})
log("obs", dict(zip(okeys, o_c.round(3))), "sd", dict(zip(okeys, sd_pl.round(3))))
for k, v in preds.items():
    log("  pred", k, dict(zip(okeys, v.round(3))))
log("abs-only ranges", J["model_comparison"]["absorption_only_CuKa_over_ZnKa_log_range"], J["model_comparison"]["absorption_only_soft_over_hard_log_range"],
    J["model_comparison"]["absorption_only_LK_log_range"])

# =========================================================== 8. ROI spectra, element screen, detector artefacts
sel_r, w_r, same_r, ring_r = real["_sel"], real["_w"], real["_same"], real["_ring"]


def roi_spectrum(msk):
    c_ = cube[msk].sum(0)
    t_ = float(lt[msk].sum())
    return c_, t_


spec = {}
for nm_, msk in [("pit (purity>=0.5)", sel_r), ("pit core (floor purity>=0.5)", np.nan_to_num(pur["floor"]) >= PURITY_MAJ),
                 ("same-phase control", same_r), ("ring 1.5-3 µm", ring_r)]:
    spec[nm_] = roi_spectrum(msk)
gain_, off_ = cal.get("gain", 1.0), cal.get("offset_keV", 0.0)
fwhm_ = cal.get("fwhm_MnKa_eV", 125.0)
SCREEN = ["C Ka", "N Ka", "O Ka", "F Ka", "Na Ka", "Mg Ka", "Al Ka", "Si Ka", "P Ka", "S Ka", "Cl Ka", "K Ka", "Ca Ka", "Sn La",
          "Mn Ka", "Fe Ka", "Ni Ka", "Pb Ma"]
ALL_FIT = SCREEN + ["Cu L", "Zn L", "Cu Ka", "Cu Kb", "Zn Ka", "Zn Kb", "Cu Ka esc", "Zn Ka esc", "Cu Kb esc",
                    "Cu Ka+Cu Ka sum", "Cu Ka+Zn Ka sum", "Zn Ka+Zn Ka sum"]
fits = {}
for nm_, (c_, t_) in spec.items():
    bg = P.snip_background(c_, m=24)
    fits[nm_] = {"live_time_s": t_, "gauss_fit_majors": P.fit_peaks(Ek, c_, bg, ["Cu L", "Zn L", "Cu Ka", "Cu Kb", "Zn Ka", "Zn Kb"],
                                                                    fwhm_mnka_eV=fwhm_, gain=gain_, offset=off_),
                 "sideband": {l: P.sideband_net(Ek, c_, P.LINES[l] * gain_ + off_, P.fwhm_kev(P.LINES[l], fwhm_)) for l in ALL_FIT}}
fits["pit (purity>=0.5)"]["n_px"] = int(sel_r.sum()); fits["same-phase control"]["n_px"] = int(same_r.sum()); fits["ring 1.5-3 µm"]["n_px"] = int(ring_r.sum())
fits["pit core (floor purity>=0.5)"]["n_px"] = int((np.nan_to_num(pur["floor"]) >= PURITY_MAJ).sum())
from scipy.stats import norm  # noqa: E402
rows_scr, pvals = [], []
A_, B_ = fits["pit (purity>=0.5)"], fits["same-phase control"]
c_pit, t_pit = spec["pit (purity>=0.5)"]; c_ctl, t_ctl = spec["same-phase control"]
for l in SCREEN + ["Cu L", "Zn L", "Cu Ka", "Cu Kb", "Zn Ka", "Zn Kb"]:
    a, b = A_["sideband"][l], B_["sideband"][l]
    # differential test: pit window vs control window scaled by the local (sideband) intensity ratio.
    cen_, fw_ = P.LINES[l] * gain_ + off_, P.fwhm_kev(P.LINES[l], fwhm_)
    d_ = np.abs(Ek - cen_) / fw_
    win, side = d_ <= 1.0, (d_ >= 1.5) & (d_ <= 3.0)
    k_ = c_pit[side].sum() / max(c_ctl[side].sum(), 1)
    exc = c_pit[win].sum() - k_ * c_ctl[win].sum()
    sd_exc = np.sqrt(c_pit[win].sum() + k_ ** 2 * c_ctl[win].sum())
    z = exc / sd_exc
    pz = float(2 * norm.sf(abs(z)))
    near_major = [m for m in P.MAJOR if m != l and abs(P.LINES[m] - P.LINES[l]) < 3.0 * fw_ + P.fwhm_kev(P.LINES[m], fwhm_)]
    rows_scr.append({"line": l, "keV": P.LINES[l], "pit_net_counts (sideband)": a["net"], "pit_sd": a["sd"],
                     "pit_LD_counts (Currie)": a["LD_counts"], "pit_detected": a["detected"],
                     "control_net_counts (sideband)": b["net"], "control_LD_counts": b["LD_counts"], "control_detected": b["detected"],
                     "pit_rate_cps": a["net"] / t_pit, "control_rate_cps": b["net"] / t_ctl,
                     "excess_in_pit_counts (vs scaled control)": float(exc), "excess_sd": float(sd_exc),
                     "excess_fraction_of_pit_window": float(exc / max(c_pit[win].sum(), 1)),
                     "z": float(z), "p": pz, "major_line_within_sidebands": ";".join(near_major),
                     "assessable": not near_major})
    if l not in P.MAJOR:
        pvals.append(pz)
adj = iter(P.holm(pvals))
for r_ in rows_scr:
    r_["p_holm (minor lines)"] = float(next(adj)) if r_["line"] not in P.MAJOR else None
with open(OUT / "element_screen.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.DictWriter(f_, fieldnames=list(rows_scr[0].keys())); w_.writeheader(); w_.writerows(rows_scr)
cum = cube.sum((0, 1))
cf = {l: P.sideband_net(Ek, cum, P.LINES[l] * gain_ + off_, P.fwhm_kev(P.LINES[l], fwhm_)) for l in ALL_FIT}
art = {"Cu Ka escape / Cu Ka": cf["Cu Ka esc"]["net"] / cf["Cu Ka"]["net"], "Zn Ka escape / Zn Ka": cf["Zn Ka esc"]["net"] / cf["Zn Ka"]["net"],
       "CuKa+CuKa sum / Cu Ka": cf["Cu Ka+Cu Ka sum"]["net"] / cf["Cu Ka"]["net"],
       "escape_detected": {l: cf[l]["detected"] for l in ["Cu Ka esc", "Zn Ka esc", "Cu Kb esc"]},
       "sum_detected": {l: cf[l]["detected"] for l in ["Cu Ka+Cu Ka sum", "Cu Ka+Zn Ka sum", "Zn Ka+Zn Ka sum"]},
       "cumulative_sideband": cf}
J["spectra"] = {"roi_fits": fits, "element_screen": rows_scr, "detector_artefacts_cumulative": art,
                "note": "SNIP background (m=24), Poisson-weighted Gaussian fit at fixed calibrated positions; LD after Currie (1968). "
                        "p values Holm-corrected over the screened lines; lines overlapping a major Cu/Zn line flagged."}
log("screen", [(r_["line"], round(r_["pit_net_counts (sideband)"]), round(r_["pit_LD_counts (Currie)"]), r_["pit_detected"], r_["control_detected"],
                round(r_["excess_fraction_of_pit_window"], 3), round(r_["z"], 1), r_["p_holm (minor lines)"], r_["assessable"]) for r_ in rows_scr])
log("artefacts", {k: v for k, v in art.items() if k != "cumulative_fit"})

# =========================================================== 9. hypothesis evidence table
T_ = TESTS
mc = J["model_comparison"]["models"]
pert = J["perturbations"]
o_pert = np.array(pert["heat_log_ratio:O Ka peak/local continuum"])
cz_pert = np.array(pert["heat_log_ratio:CuKa/ZnKa"])
HYP = [
    {"id": "H1", "hypothesis": "Geometry only (exit-path absorption, take-off/shadowing, generation)",
     "evidence_for": f"Soft/hard continuum {T_['log_ratio:cont soft/hard']['real']:+.3f} (placebo z {T_['log_ratio:cont soft/hard']['z']:.1f}) and L/K "
                     f"{T_['log_ratio:L/K']['real']:+.3f} (z {T_['log_ratio:L/K']['z']:.1f}) fall as an absorption ray trace predicts; "
                     f"geometry model improves chi2 from {mc['M1 generation only']['chi2_diag']:.0f} to {mc['M2 geometry only: exit-path absorption + generation (H1)']['chi2_diag']:.0f}.",
     "evidence_against": f"Cannot produce the Cu Ka/Zn Ka change: absorption-only range {J['model_comparison']['absorption_only_CuKa_over_ZnKa_log_range'][0]:+.4f}..{J['model_comparison']['absorption_only_CuKa_over_ZnKa_log_range'][1]:+.4f} vs observed {T_['log_ratio:CuKa/ZnKa']['real']:+.3f}; "
                         f"cannot produce an O excess relative to the local continuum ({T_['log_ratio:O Ka peak/local continuum']['real']:+.3f}, z {T_['log_ratio:O Ka peak/local continuum']['z']:.1f}).",
     "verdict": "SUPPORTED as the main cause of the intensity loss; NOT sufficient alone"},
    {"id": "H2", "hypothesis": "Real Cu enrichment / Zn depletion of the pit material",
     "evidence_for": f"Cu Ka/Zn Ka {T_['log_ratio:CuKa/ZnKa']['real']:+.3f} (z {T_['log_ratio:CuKa/ZnKa']['z']:.1f}, perm p {T_['log_ratio:CuKa/ZnKa']['p_two_sided_perm']:.3f}); pit Cu {real['measured_wt']:.1f} wt% vs outside-inpainted {real['expected_inpaint_wt']:.1f} (placebo-corrected {J['cu_decision_primary']['estimate_wt']:+.1f}, 95% CI {J['cu_decision_primary']['ci95_wt'][0]:+.1f}..{J['cu_decision_primary']['ci95_wt'][1]:+.1f}).",
     "evidence_against": f"Magnitude equals the alpha-beta contrast ({DELTA_ALPHA:.3f} in log Cu/Zn); pit Cu {real['measured_wt']:.1f} = alpha {alpha_ref:.1f} wt% "
                         f"(diff {d_alpha:+.2f}); the effect vanishes under registrations inside the EDS uncertainty (range of the Cu/Zn statistic {np.nanmin(cz_pert):+.3f}..{np.nanmax(cz_pert):+.3f}).",
     "verdict": "NOT DISTINGUISHABLE from H4 at 0.44 µm EDS sampling; no evidence of Cu enrichment beyond alpha-phase composition"},
    {"id": "H3", "hypothesis": "Inclusion, debris, oxide or polishing residue",
     "evidence_for": f"O Ka peak/local continuum {T_['log_ratio:O Ka peak/local continuum']['real']:+.3f} (x{np.exp(T_['log_ratio:O Ka peak/local continuum']['real']):.2f}; placebo z {T_['log_ratio:O Ka peak/local continuum']['z']:.1f}, perm p {T_['log_ratio:O Ka peak/local continuum']['p_two_sided_perm']:.3f}); "
                     f"O net counts exceed the Currie limit in the pit but not in the same-phase control; adding an O excess lowers chi2 by {mc['M5 free Cu/Zn shift + geometry (H5: H1+H2/H4)']['chi2_diag'] - mc['M6 free Cu/Zn shift + geometry + O-bearing surface film (H5 incl. H3)']['chi2_diag']:.0f}.",
     "evidence_against": "No foreign heavy element: Si, Al, S, Cl, K, Ca, Fe, Ni, Sn, Pb show no pit excess after Holm correction; C not elevated; "
                         "an inclusion would have lowered K-line totals (K total change "
                         f"{T_['log_ratio:K total (Cu Ka + Zn Ka fit)']['real']:+.3f}, z {T_['log_ratio:K total (Cu Ka + Zn Ka fit)']['z']:.1f}).",
     "verdict": "PARTLY SUPPORTED: a thin O-bearing film (oxide/residue) on the pit surface; NOT a bulk inclusion"},
    {"id": "H4", "hypothesis": "Spatial mixing / registration / nearby alpha-beta boundary",
     "evidence_for": f"Pit lies {real['pit_boundary_distance_um']:.1f} µm from a phase boundary; BSD (flat pixels, 0-0.5 µm rim) is alpha-rich while 0.5-1.5 µm is beta-rich; "
                     f"the pit-free EDS registration is constrained to ±{J['eds_registration']['halfwidth_across_boundaries_um']:.2f} µm across boundaries but only ±{J['eds_registration']['halfwidth_along_boundaries_um']:.1f} µm along them; "
                     f"the zero-parameter 'alpha footprint' model fits as well as a free Cu/Zn shift (chi2 {mc['M4 alpha-phase footprint (fixed alpha-beta shift) + geometry (H4)']['chi2_diag']:.1f} vs {mc['M5 free Cu/Zn shift + geometry (H5: H1+H2/H4)']['chi2_diag']:.1f}).",
     "evidence_against": "The phase under the pit cannot be observed directly: BSD inside the pit is topography-confounded and the EDS footprint averages over it.",
     "verdict": (f"PLAUSIBLE and the most economical explanation of the Cu/Zn shift (no extra parameter); Akaike weight of the alpha-footprint model "
                 f"{mc['M7 alpha-phase footprint + geometry + O-bearing surface film (H4+H3)']['akaike_weight_diag']:.2f} with independent noise but "
                 f"{mc['M7 alpha-phase footprint + geometry + O-bearing surface film (H4+H3)']['akaike_weight_full']:.2f} with full covariance, so H2 vs H4 is NOT decided")},
    {"id": "H5", "hypothesis": "Several mechanisms together",
     "evidence_for": f"Best model by AIC (independent noise): {min(mc, key=lambda k: mc[k]['AIC_diag'])}; with full placebo covariance: {min(mc, key=lambda k: mc[k]['AIC_full'])}. "
                     "Geometry explains the soft-X-ray loss, alpha-phase composition the Cu/Zn ratio, an O-bearing film the O excess.",
     "evidence_against": f"Even the best model leaves chi2 {min(m['chi2_diag'] for m in mc.values()):.0f} for {nobs} observables: the phi(rho z) and surface models are approximate, "
                         "and the hard-continuum deficit is larger than the K-line deficit.",
     "verdict": "BEST SUPPORTED overall (H1 + H4, with a minor H3 surface film)"},
]
J["hypotheses"] = HYP
with open(OUT / "hypothesis_evidence.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.DictWriter(f_, fieldnames=list(HYP[0].keys())); w_.writeheader(); w_.writerows(HYP)
for h_ in HYP:
    log(h_["id"], h_["verdict"])

# placebo table and region support table as CSV
with open(OUT / "placebo_tests.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.writer(f_); w_.writerow(["statistic", "real", "placebo_mean", "placebo_sd", "z", "p_perm", "n_placebos"])
    for k, v in TESTS.items():
        w_.writerow([k, v["real"], v["placebo_mean"], v["placebo_sd"], v["z"], v["p_two_sided_perm"], v["n_placebos"]])
with open(OUT / "region_support.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.writer(f_); w_.writerow(["region", "n_px_purity>=0.5", "n_px_purity>=0.8", "max_purity", "effective_n", "inscribed_width_um", "resolved"])
    for k, v in support.items():
        w_.writerow([k, v["n_eds_px_purity>=0.5"], v["n_eds_px_purity>=0.8"], v["max_purity"], v["effective_n (sum of purity)"],
                     v.get("inscribed_width_um", ""), v.get("resolved_at_EDS_sampling", "")])
J["outputs"] = sorted(p_.name for p_ in OUT.glob("*"))
dump_json(J, OUT / "pit_chemistry.json")

# arrays for figures
np.savez_compressed(OUT / "figure_data.npz", fcu=fcu, exp_map=real["_exp_map"], sel=real["_sel"], w=real["_w"], same=real["_same"], ring=real["_ring"],
                    known=real["_known"], pit_pur=np.nan_to_num(pur["pit"]), floor_pur=np.nan_to_num(pur["floor"]), EX=EX, EY=EY,
                    slope_e=slope_e, gx_e=gx_e, gy_e=gy_e, Lk=Lk, SHc=SHc, fld=fld, chi_geo=chi_geo, AZ=AZ, TO=TO,
                    placebo_O=np.array([p_["log_ratio:O Ka peak/local continuum"] for p_ in placebos]),
                    placebo_CZ=np.array([p_["log_ratio:CuKa/ZnKa"] for p_ in placebos]),
                    placebo_dI=np.array([p_["delta_inpaint"] for p_ in placebos]),
                    placebo_dS=np.array([p_["delta_same_phase"] for p_ in placebos]),
                    placebo_shift=np.array([p_["shift_px"] for p_ in placebos]),
                    spec_pit=spec["pit (purity>=0.5)"][0], spec_ctl=spec["same-phase control"][0], spec_ring=spec["ring 1.5-3 µm"][0],
                    spec_core=spec["pit core (floor purity>=0.5)"][0],
                    t_pit=spec["pit (purity>=0.5)"][1], t_ctl=spec["same-phase control"][1], t_ring=spec["ring 1.5-3 µm"][1],
                    t_core=spec["pit core (floor purity>=0.5)"][1], Ek=Ek, bsd_cu=bsd_cu[::2, ::2], Hwin=Hwin)
log("written", OUT / "pit_chemistry.json")

# figures B03-B09 (read only the files written above)
import runpy  # noqa: E402
runpy.run_path(str(Path(__file__).parent / "plot_brass_pit.py"), run_name="__main__")
