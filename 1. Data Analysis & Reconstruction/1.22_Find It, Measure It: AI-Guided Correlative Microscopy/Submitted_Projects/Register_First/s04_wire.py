import json
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from sklearn.cluster import KMeans

# --- settings ---
W = "raw/FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths/Wire_Dataset/data/Superconducting_Wire/AFM_SEM_EDS/"
S = "raw/Wire_EDS_Supplement_20261215/ring2_440um/"
OUT = "results/wire.json"
OUT_NPZ = "results/wire.npz"
SMOOTH = 3.0               # px, EDS map smoothing (maps are noisy)
SEARCH = 40                # px (EDS grid) for the AFM shift search
N_BOOT = 200
SEED = 0

res = {}
rng = np.random.default_rng(SEED)
# --- 60 um field: phases from the Cu, Nb, Sn maps ---
m = {}
for el in ("Cu", "Nb", "Sn", "Ta"):
    a = tifffile.imread(W + "eds_%s_60um_1000px.tif" % el).astype(float)
    m[el] = ndi.gaussian_filter(np.nan_to_num(a), SMOOTH)
X = np.stack([(m[el] - m[el].mean()) / m[el].std() for el in ("Cu", "Nb", "Sn")], -1).reshape(-1, 3)
km = KMeans(n_clusters=3, n_init=5, random_state=SEED).fit(X[::7])
lab = km.predict(X).reshape(m["Cu"].shape)
cen = km.cluster_centers_
order = np.argsort(cen[:, 0])                     # most Cu-rich last
names = {}
names[order[-1]] = "Cu matrix"
names[order[0]] = "Nb-Sn filament core"
names[order[1]] = "interface / Sn-bronze"
res["phase_fractions_60um"] = {names[k]: round(float((lab == k).mean()), 3) for k in range(3)}
# is the stored Ta map structured? correlation with the other maps
res["ta_map_corr"] = {el: round(float(np.corrcoef(m["Ta"].ravel(), m[el].ravel())[0, 1]), 3) for el in ("Cu", "Nb", "Sn")}
print("phases:", res["phase_fractions_60um"], "Ta map r:", res["ta_map_corr"])

# --- AFM: the "60 um" export is the same image as the 20 um scan; place the 20 um scan in the EDS field ---
a60 = tifffile.imread(W + "afm_topography_retrace_60um_500px.tif").astype(float)
a20 = tifffile.imread(W + "afm_topography_retrace_20um_500px.tif").astype(float)
h60 = a60 - ndi.gaussian_filter(a60, 60)
h20 = a20 - ndi.gaussian_filter(a20, 60)
same = np.corrcoef(h60.ravel(), h20.ravel())[0, 1]
npx = int(round(1000 * 20 / 60))
afm = ndi.zoom(a20, npx / 500, order=1)
afm = afm - ndi.gaussian_filter(afm, 60)
A_ = (afm - afm.mean()) / afm.std()
R_ = (m["Nb"] - m["Nb"].mean()) / m["Nb"].std()
cc = fftconvolve(R_, A_[::-1, ::-1], mode="valid") / A_.size
oy, ox = np.unravel_index(np.abs(cc).argmax(), cc.shape)
sig = (np.abs(cc).max() - np.abs(cc).mean()) / cc.std()
nom_x = (-10.568705505084736 + 34.76) / 0.06
res["afm_registration"] = {"afm60_equals_afm20_r": round(float(same), 3),
                           "afm20_origin_in_eds_px_rc": [int(oy), int(ox)], "peak_r": round(float(cc[oy, ox]), 3),
                           "peak_sigma": round(float(sig), 1), "nominal_origin_x_px": round(nom_x, 0)}
print("AFM:", res["afm_registration"])

# --- polishing relief by phase (AFM 20 um), bootstrap over 20 x 20 px blocks ---
hh = afm[10:-10, 10:-10]
ll = lab[oy + 10:oy + npx - 10, ox + 10:ox + npx - 10][:hh.shape[0], :hh.shape[1]]
hh = hh[:ll.shape[0], :ll.shape[1]]
rel = {names[k]: float(np.median(hh[ll == k])) for k in range(3)}
res["afm_height_by_phase_nm"] = {k: round(v * 1e3, 1) for k, v in rel.items()}
d_obs = (hh[ll == order[0]].mean() - hh[ll == order[-1]].mean()) * 1e3     # mean, like the bootstrap
nb_ = hh.shape[0] // 20
boots = []
for b_ in range(N_BOOT):
    sel = rng.integers(0, nb_ * nb_, nb_ * nb_)
    mask_f = np.zeros(nb_ * nb_)
    np.add.at(mask_f, sel, 1)
    wgt = np.kron(mask_f.reshape(nb_, nb_), np.ones((20, 20)))
    wgt = np.pad(wgt, ((0, hh.shape[0] - wgt.shape[0]), (0, hh.shape[1] - wgt.shape[1])))
    f_ = np.average(hh[ll == order[0]], weights=wgt[ll == order[0]] + 1e-12)
    c_ = np.average(hh[ll == order[-1]], weights=wgt[ll == order[-1]] + 1e-12)
    boots.append((f_ - c_) * 1e3)
res["relief_filament_minus_cu_nm"] = {"mean_difference": round(float(d_obs), 1),
                                      "bootstrap_95": [round(float(np.percentile(boots, 2.5)), 1),
                                                       round(float(np.percentile(boots, 97.5)), 1)]}
print("relief:", res["afm_height_by_phase_nm"], res["relief_filament_minus_cu_nm"])
afm_r = np.full(m["Nb"].shape, np.nan)
afm_r[oy:oy + npx, ox:ox + npx] = afm[:npx, :npx]

# --- 700 um overview: subelements, Sn/Nb ratio per subelement, outliers to measure next ---
o = {}
for el in ("Cu", "Nb", "Sn", "O", "Si", "Al", "C"):
    o[el] = np.nan_to_num(tifffile.imread(W + "eds_%s_700um_1000px.tif" % el).astype(float))
nb7 = ndi.gaussian_filter(o["Nb"], 2)
sn7 = ndi.gaussian_filter(o["Sn"], 2)
cu7 = ndi.gaussian_filter(o["Cu"], 6)
core_mask = ndi.binary_fill_holes(ndi.gaussian_filter(o["Nb"] + o["Sn"], 12) > 0.5 * np.percentile(ndi.gaussian_filter(o["Nb"] + o["Sn"], 12), 99))
core_mask = ndi.binary_opening(core_mask, iterations=5)
# barrier: Nb-rich ring at the core edge
dist = ndi.distance_transform_edt(core_mask)
ring = (dist > 0) & (dist < 12)
res["barrier_nb_ring_vs_core_nb"] = round(float(nb7[ring].mean() / nb7[core_mask & (dist > 40)].mean()), 2)
# subelements: local maxima of smoothed Nb+Sn inside the core
fil = ndi.gaussian_filter(o["Nb"] + o["Sn"], 3)
pk = (fil == ndi.maximum_filter(fil, 13)) & core_mask & (dist > 15)
pts = np.argwhere(pk)
rows = []
for y, x in pts:
    sl = (slice(max(0, y - 5), y + 6), slice(max(0, x - 5), x + 6))
    nbv = o["Nb"][sl].sum()
    snv = o["Sn"][sl].sum()
    # map values are recorded intensities, not counts: the spread between neighbouring
    # 5 x 5 sub-blocks stands in for the measurement error
    parts = []
    for dy in (-3, 3):
        for dx in (-3, 3):
            s2 = (slice(max(0, y + dy - 2), y + dy + 3), slice(max(0, x + dx - 2), x + dx + 3))
            parts.append(o["Sn"][s2].sum() / max(o["Nb"][s2].sum(), 1e-12))
    rows.append((y, x, snv / nbv, np.std(parts) / 2.0))
rows = np.array(rows)
ratio = rows[:, 2]
med = np.median(ratio)
mad = 1.4826 * np.median(np.abs(ratio - med))
z = (ratio - med) / np.sqrt(mad ** 2 + rows[:, 3] ** 2)
idx = np.argsort(z)
rad = np.hypot(rows[:, 0] - 500, rows[:, 1] - 500)
res["subelements"] = {"n": int(len(rows)), "sn_nb_ratio_median": round(float(med), 3),
                      "sn_nb_ratio_robust_sd": round(float(mad), 3),
                      "r_ratio_vs_radius": round(float(np.corrcoef(ratio, rad)[0, 1]), 3)}
rec = []
for i in list(idx[:3]) + list(idx[-2:]):
    rec.append({"centre_px_rc": [int(rows[i, 0]), int(rows[i, 1])],
                "centre_um_from_field_centre": [round(float((rows[i, 1] - 500) * 0.7), 1), round(float((500 - rows[i, 0]) * 0.7), 1)],
                "sn_nb_ratio": round(float(ratio[i]), 3), "z": round(float(z[i]), 2),
                "reason": "Sn-poor subelement" if z[i] < 0 else "Sn-rich subelement",
                "next_measurement": "60 um SE/EDS map + 60 um AFM (as in the detailed field)"})
rec.append({"centre": "core edge (Nb barrier ring)", "reason": "barrier continuity and Sn leakage into the Cu stabilizer",
            "next_measurement": "EDS line scans across the barrier at 4 positions, 20 um AFM for relief steps"})
res["overview_recommendations"] = rec
print("subelements:", res["subelements"])
for r_ in rec:
    print(r_)

# --- supplement cube: is there Ta (M line 1.71 keV) or only Si (K line 1.74 keV)? ---
sp = np.load(S + "spectra.npz")["spectra"]
E = np.load(S + "energy_nominal_eV.npy")
nbs = ndi.gaussian_filter(tifffile.imread(S + "r06_eds_Nb.tif").astype(float), 2)
cus = ndi.gaussian_filter(tifffile.imread(S + "r06_eds_Cu.tif").astype(float), 2)
sis = ndi.gaussian_filter(tifffile.imread(S + "r06_eds_Si.tif").astype(float), 2)
w = (E > 1500) & (E < 2000)
e = E[w]
ta = {}
for nm_, mk in (("filament core", nbs > np.percentile(nbs, 75)),
                ("Cu stabilizer", (cus > np.percentile(cus, 80)) & ~(nbs > np.percentile(nbs, 75))),
                ("mount (Si-rich)", sis > np.percentile(sis, 90))):
    s = sp[mk].sum(0)
    bg = np.interp(e, [1500, 2000], [s[(E > 1450) & (E < 1550)].mean(), s[(E > 1950) & (E < 2050)].mean()])
    net = np.clip(s[w] - bg, 0, None)
    pkm = (e > 1650) & (e < 1800)
    ta[nm_] = {"net_counts_per_px": round(float(net[pkm].sum() / mk.sum()), 3),
               "centroid_eV": round(float((net[pkm] * e[pkm]).sum() / max(net[pkm].sum(), 1e-9)), 0)}
res["peak_1p7keV_Ta_or_Si"] = ta
print("1.7 keV peak:", ta)

json.dump(res, open(OUT, "w"), indent=1)
np.savez_compressed(OUT_NPZ, lab=lab.astype(np.uint8), afm=afm_r.astype(np.float32), names=np.array([names[k] for k in range(3)]),
                    se7=o["Cu"].astype(np.float32), nb7=nb7.astype(np.float32), pts=rows, z=z, core=core_mask)
print("wrote", OUT)
