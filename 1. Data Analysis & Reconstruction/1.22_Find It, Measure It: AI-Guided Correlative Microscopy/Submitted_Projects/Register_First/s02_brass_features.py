import json
import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.filters import sato, threshold_otsu

# --- settings ---
D = "raw/FusionScope_Hackathon_Brass_Dataset_20261202/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass/"
GEO = "results/brass_geometry.npz"
OUT = "results/brass_features.json"
OUT_NPZ = "results/brass_features.npz"
N_PX = 1000
PX_UM = 27.8688 / 1000
SEM_X = (516.8656306266785, 544.7344584465027)      # um, stored SEM scan extent
SEM_Y = (-266.4344115257263, -238.5655837059021)
EDS_X = (508.6000967025757, 548.6000967025757)      # um, stored EDS map extent (90 x 90)
EDS_Y = (-269.59997832775116, -229.59997832775116)
K_LINES = {"Cu": 8048.0, "Zn": 8639.0}             # K lines: not absorbed by the pit walls, unlike L lines
L_LINES = {"Cu": 930.0, "Zn": 1012.0}
WIN = 144                  # px window (~4 um) for ranking
STRIDE = 48
TOP = 5

res = {}
# --- EDS: Cu fraction from K-line counts per EDS pixel, with Poisson uncertainty ---
cube = np.load(D + "EDS/eds_spectral_cube_counts.npy")
E = np.load(D + "EDS/eds_spectral_energy_eV.npy")
cnt = {}
for el, e in K_LINES.items():
    w = (E > e - 120) & (E < e + 120)
    bg = (E > e + 300) & (E < e + 500)
    cnt[el] = cube[:, :, w].sum(2) - cube[:, :, bg].sum(2) * w.sum() / bg.sum()
cu_k = ndi.gaussian_filter(cnt["Cu"], 1.0) * 9          # 3x3-equivalent counts
zn_k = ndi.gaussian_filter(cnt["Zn"], 1.0) * 9
frac = cu_k / (cu_k + zn_k)
frac_sd = np.sqrt(frac * (1 - frac) / (cu_k + zn_k))     # binomial error of the ratio
cntL = {}
for el, e in L_LINES.items():
    w = (E > e - 40) & (E < e + 40)
    cntL[el] = cube[:, :, w].sum(2)

# --- place EDS pixels on the SEM grid. Scale from the stored extents; offset from the data: ---
# total EDS counts drop where the surface is low (shadowing), so they track the BSD relief map
scale = (SEM_X[1] - SEM_X[0]) / (EDS_X[1] - EDS_X[0]) * 90 / N_PX
g = np.load(GEO)
zs = g["zs"].astype(float)
zl = ndi.gaussian_filter(zs, 8)[::10, ::10]
idx = np.arange(100) * 10 + 5
tot_c = ndi.gaussian_filter(cube.sum(2), 0.7)
best = (-2.0, 0.0, 0.0)
for a0 in np.arange(0, 35, 0.5):
    for c0 in np.arange(0, 35, 0.5):
        EY, EX = np.meshgrid(c0 + scale * idx, a0 + scale * idx, indexing="ij")
        t = ndi.map_coordinates(tot_c, [EY, EX], order=1)
        r = np.corrcoef(t.ravel(), zl.ravel())[0, 1]
        if r > best[0]:
            best = (r, a0, c0)
r_reg, a0, c0 = best
EY, EX = np.meshgrid(7.0 + scale * idx, 17.0 + scale * idx, indexing="ij")
r_sup = np.corrcoef(ndi.map_coordinates(tot_c, [EY, EX], order=1).ravel(), zl.ravel())[0, 1]
ex_ext = (SEM_X[0] - EDS_X[0]) / (EDS_X[1] - EDS_X[0]) * 90 - 0.5
ey_ext = (EDS_Y[1] - SEM_Y[1]) / (EDS_Y[1] - EDS_Y[0]) * 90 - 0.5
res["eds_registration"] = {"offset_eds_px_xy": [a0, c0], "r_counts_vs_relief": round(float(r_reg), 3),
                           "stored_extent_offset_eds_px_xy": [round(ex_ext, 1), round(ey_ext, 1)],
                           "supplied_on_grid_offset_eds_px_xy": [17.0, 7.0],
                           "r_counts_vs_relief_supplied_placement": round(float(r_sup), 3),
                           "correction_um_vs_supplied": [round((a0 - 17.0) * 40 / 90, 2), round((c0 - 7.0) * 40 / 90, 2)]}
print("EDS registration:", res["eds_registration"])
pix = np.arange(N_PX) + 0.5
EY, EX = np.meshgrid(c0 + scale * pix, a0 + scale * pix, indexing="ij")
cuf = ndi.map_coordinates(frac, [EY, EX], order=1)
cuf_sd = ndi.map_coordinates(frac_sd, [EY, EX], order=1)

# --- phases: two-class split of the K-line Cu fraction, with a per-pixel probability ---
thr = threshold_otsu(cuf)
p_cu = 0.5 * (1 + np.tanh((cuf - thr) / (np.sqrt(2) * cuf_sd) * 1.128))   # ~ normal CDF
res["phase"] = {"cu_fraction_threshold": round(float(thr), 4),
                "cu_rich_area_fraction": round(float((p_cu > 0.5).mean()), 3),
                "uncertain_area_fraction(0.2<p<0.8)": round(float(((p_cu > 0.2) & (p_cu < 0.8)).mean()), 3),
                "cu_fraction_cu_rich": round(float(cuf[p_cu > 0.5].mean()), 4),
                "cu_fraction_zn_rich": round(float(cuf[p_cu <= 0.5].mean()), 4)}
print("phases:", res["phase"])

# --- relief: saved BSD shape-from-shading height (validated against AFM in s01), scaled to um ---
hz = g["hz"].astype(float)
ok = np.isfinite(hz)
ksf = np.sum(zs[ok] * hz[ok]) / np.sum(zs[ok] ** 2)
resid = hz[ok] - ksf * zs[ok]
hgt = ksf * zs
res["relief_scale_um_per_unit"] = round(float(ksf), 4)
res["relief_residual_rms_nm"] = round(float(resid.std() * 1e3), 1)
pit = hgt < np.percentile(hgt, 0.5)
pit = ndi.binary_opening(pit, iterations=2)
lab, nl = ndi.label(pit)
big = int(np.argmax(ndi.sum(pit, lab, range(1, nl + 1)))) + 1
pit = lab == big
pcy, pcx = np.argwhere(pit).mean(0)
res["pit"] = {"centre_px_rc": [round(float(pcy)), round(float(pcx))],
              "area_um2": round(float(pit.sum() * PX_UM ** 2), 2),
              "depth_nm_shape_from_shading": round(float(-hgt[pit].min() * 1e3), 0)}

# --- the pit in EDS: soft L lines drop, hard K lines do not -> shadowing by relief, not chemistry ---
tot = cube.sum(2)
zc = (tot - np.median(tot)) / (1.4826 * np.median(np.abs(tot - np.median(tot))))
lab2, n2 = ndi.label(zc < -3)
b2 = int(np.argmax(ndi.sum(np.ones_like(zc), lab2, range(1, n2 + 1)))) + 1
m = lab2 == b2
ring = ndi.binary_dilation(m, iterations=4) & ~ndi.binary_dilation(m, iterations=1)
rat = {}
for nm_, src in (("Cu_L", cntL["Cu"]), ("Zn_L", cntL["Zn"]), ("Cu_K", cnt["Cu"]), ("Zn_K", cnt["Zn"])):
    rat[nm_] = round(float(src[m].mean() / src[ring].mean()), 3)
res["pit_eds_line_ratio_vs_surroundings"] = rat
print("pit EDS ratios (deficit cluster / ring):", rat)

# --- scratches: thin ridges in the slope magnitude (polishing relief, not composition) ---
slope = np.hypot(*np.gradient(ndi.gaussian_filter(hgt, 1.5), PX_UM))
ridge = sato(slope, sigmas=[1.5, 3], black_ridges=False)
scr = ridge > np.percentile(ridge, 95)
res["scratch_area_fraction"] = round(float(scr.mean()), 3)

# --- contrast: what explains the BSD sum? registered K-line Cu fraction vs relief slope ---
qs = [tifffile.imread(D + "SEM_BSD_AFM/bsd_%s.tif" % k).astype(float) for k in ("NE", "NW", "SE", "SW")]
bsum = sum(np.where(np.isfinite(a_), a_, np.nanmedian(a_)) for a_ in qs)
cols_ = [ndi.gaussian_filter(cuf, 8), ndi.gaussian_filter(slope, 8)]
Xr = np.stack([(c_ - c_.mean()) / c_.std() for c_ in cols_] + [np.ones_like(cuf)], -1).reshape(-1, 3)
yb = ndi.gaussian_filter(bsum, 8)
yb = ((yb - yb.mean()) / yb.std()).ravel()
bc = np.linalg.lstsq(Xr, yb, rcond=None)[0]
res["bsd_sum_regression"] = {"beta_cu_fraction_K": round(float(bc[0]), 3), "beta_relief_slope": round(float(bc[1]), 3),
                             "r2": round(float(1 - np.mean((Xr @ bc - yb) ** 2) / np.var(yb)), 3)}
print("BSD sum regression:", res["bsd_sum_regression"])

# --- query: "Cu-rich regions with notable surface relief; where to measure roughness?" ---
afm_cov = np.isfinite(hz)
cands = []
for y0 in range(0, N_PX - WIN + 1, STRIDE):
    for x0 in range(0, N_PX - WIN + 1, STRIDE):
        sl = (slice(y0, y0 + WIN), slice(x0, x0 + WIN))
        hh = hgt[sl]
        yy_, xx_ = np.mgrid[0:WIN, 0:WIN]
        P = np.stack([yy_.ravel(), xx_.ravel(), np.ones(WIN * WIN)], 1)
        hp = hh.ravel() - P @ np.linalg.lstsq(P, hh.ravel(), rcond=None)[0]   # plane-levelled
        rq = hp.std()
        pc = p_cu[sl].mean()
        pc_sd = np.sqrt(np.mean(p_cu[sl] * (1 - p_cu[sl])) / max(1.0, (WIN / 20.0) ** 2))
        rq_sd = res["relief_residual_rms_nm"] * 1e-3 / (WIN / 20.0)     # residual vs AFM, ~20 px correlation
        cands.append({"y0": y0, "x0": x0, "p_cu_rich": pc, "rq_um": rq, "rq_sd_um": rq_sd,
                      "pit": bool(pit[sl].any()), "scratch_frac": float(scr[sl].mean()),
                      "afm_covered": float(afm_cov[sl].mean()), "score": pc * rq})
# greedy non-overlapping pick of the best windows
cands.sort(key=lambda c: -c["score"])
picked = []
for c in cands:
    if c["p_cu_rich"] < 0.5:
        continue
    if all(abs(c["y0"] - p["y0"]) >= WIN or abs(c["x0"] - p["x0"]) >= WIN for p in picked):
        picked.append(c)
    if len(picked) == TOP:
        break
rec = []
for i, c in enumerate(picked):
    cy = c["y0"] + WIN / 2
    cx = c["x0"] + WIN / 2
    why = ["EDS K-line Cu fraction (p Cu-rich %.2f)" % c["p_cu_rich"],
           "BSD shape-from-shading relief Rq %.0f +- %.0f nm" % (c["rq_um"] * 1e3, c["rq_sd_um"] * 1e3)]
    if c["pit"]:
        why.append("contains the pit (AFM: deep depression; EDS: L-line shadowing)")
    if c["scratch_frac"] > 0.08:
        why.append("polishing scratches: %.0f %% of window" % (c["scratch_frac"] * 100))
    action = "AFM 4 um x 4 um, 256 px, roughness (Rq, Ra)"
    if c["afm_covered"] > 0.9:
        action = "already inside the AFM field: read Rq from the existing scan"
    elif c["afm_covered"] > 0.1:
        action = "AFM 4 um scan; partly inside the existing AFM field (use the overlap to check the relief scale)"
    rec.append({"rank": i + 1, "centre_px_rc": [int(cy), int(cx)],
                "centre_um_xy": [round(SEM_X[0] + cx * PX_UM, 2), round(SEM_Y[1] - cy * PX_UM, 2)],
                "p_cu_rich": round(float(c["p_cu_rich"]), 2), "rq_nm": round(float(c["rq_um"] * 1e3), 1),
                "rq_sd_nm": round(float(c["rq_sd_um"] * 1e3), 1), "evidence": why, "next_measurement": action})
res["query"] = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"
res["recommendations"] = rec
for r_ in rec:
    print(r_)

# --- where EDS would help most: windows whose phase is least certain ---
unc = [c for c in cands if 0.35 < c["p_cu_rich"] < 0.65]
unc.sort(key=lambda c: abs(c["p_cu_rich"] - 0.5))
eds_rec = []
for c in unc:
    if all(abs(c["y0"] - p[0]) >= WIN or abs(c["x0"] - p[1]) >= WIN for p in eds_rec):
        eds_rec.append((c["y0"], c["x0"], c["p_cu_rich"]))
    if len(eds_rec) == 3:
        break
res["eds_recommendations"] = [{"centre_px_rc": [int(a + WIN / 2), int(b + WIN / 2)], "p_cu_rich": round(float(p), 2),
                               "next_measurement": "EDS point spectra on both sides of the boundary, K lines, "
                                                   "longer dwell (phase uncertain)"} for a, b, p in eds_rec]

json.dump(res, open(OUT, "w"), indent=1)
np.savez_compressed(OUT_NPZ, p_cu=p_cu.astype(np.float32), hgt=hgt.astype(np.float32), pit=pit, scr=scr,
                    afm_cov=afm_cov)
print("wrote", OUT)
