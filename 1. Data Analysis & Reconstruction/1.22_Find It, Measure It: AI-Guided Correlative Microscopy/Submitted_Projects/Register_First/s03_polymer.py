import json
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage.feature import blob_log

# --- settings ---
D = "raw/FusionScope_Hackathon_Polymer_Dataset_20261202/FusionScope_Hackathon_Polymer_Dataset_20261202/data/Polymer/fine_area/"
OUT = "results/polymer.json"
OUT_NPZ = "results/polymer.npz"
BSD_UM = 40.0 / 1000                 # um per BSD pixel
AFM_UM = 21.98882484436035 / 500     # um per AFM/FIRE pixel
OFF_UM = (-525.5999073982239 + 534.5999789237976, -69.80007630586624 + 78.90002474188805)   # AFM origin in BSD field
SEARCH = 60                          # px, registration search
SOFT = 0.5                           # a feature is 'compliant' if its stiffness < 0.5 x matrix
WIN = 125                            # px (5 um) windows for the measurement plan

res = {}
# --- BSD: composition sum, relief (quadrant asymmetry) ---
q = {}
for k in ("ne", "nw", "se", "sw"):
    a = tifffile.imread(D + "SEM_BSD_AFM/bsd_%s.tif" % k).astype(float)
    q[k] = np.where(np.isfinite(a), a, np.nanmedian(a))
tot = q["ne"] + q["nw"] + q["se"] + q["sw"]
gx = ndi.gaussian_filter(((q["ne"] + q["se"]) - (q["nw"] + q["sw"])) / tot, 1.5)
gy = ndi.gaussian_filter(((q["ne"] + q["nw"]) - (q["se"] + q["sw"])) / tot, 1.5)
asym = np.hypot(gx, gy)
comp = ndi.gaussian_filter(tot, 1.5)
se = tifffile.imread(D + "SEM_BSD_AFM/sem_se_7p5kV.tif").astype(float)

# --- FIRE maps onto the BSD grid: stored origins and pixel sizes, offset refined on the droplets ---
stiff = tifffile.imread(D + "SEM_BSD_AFM/fire_stiffness_trace.tif").astype(float)
adh = tifffile.imread(D + "SEM_BSD_AFM/fire_adhesion_trace.tif").astype(float)
topo = tifffile.imread(D + "SEM_BSD_AFM/fire_topography_trace_processed.tif").astype(float)
n = tot.shape[0]
yy, xx = np.mgrid[0:n, 0:n]
s_map = AFM_UM / BSD_UM
# compliant droplets (low stiffness) and dark BSD disks coincide; full-field FFT search at the stored scale
bgc = ndi.median_filter(comp, 41)
Bd = np.clip(-(comp - bgc) / np.std(comp - bgc), 0, None)
Bd = Bd - Bd.mean()
lsf = -np.log(np.clip(ndi.gaussian_filter(stiff, 1.5), 1, None))
Fz = ndi.zoom(lsf, s_map, order=1)
Fz = (Fz - Fz.mean()) / Fz.std()
cc = fftconvolve(Bd, Fz[::-1, ::-1], mode="valid")
oy0, ox0 = np.unravel_index(cc.argmax(), cc.shape)
peak_sigma = (cc.max() - cc.mean()) / cc.std()
nom = (OFF_UM[1] / BSD_UM, OFF_UM[0] / BSD_UM)
ry = (yy - oy0) / s_map
rx = (xx - ox0) / s_map
inside = (ry >= 2) & (ry < 497) & (rx >= 2) & (rx < 497)
v1 = ndi.map_coordinates(lsf, [ry, rx], order=1)
r_reg = np.corrcoef(v1[inside], -comp[inside])[0, 1]
ry0 = (yy - nom[0]) / s_map
rx0 = (xx - nom[1]) / s_map
in0 = (ry0 >= 0) & (ry0 < 499) & (rx0 >= 0) & (rx0 < 499)
v0 = ndi.map_coordinates(lsf, [ry0, rx0], order=1)
r_nom = np.corrcoef(v0[in0], -comp[in0])[0, 1]
oy = oy0 - nom[0]
ox = ox0 - nom[1]
stiff_g = np.where(inside, ndi.map_coordinates(stiff, [ry, rx], order=1), np.nan)
adh_g = np.where(inside, ndi.map_coordinates(adh, [ry, rx], order=1), np.nan)
topo_g = np.where(inside, ndi.map_coordinates(topo, [ry, rx], order=1), np.nan)
res["registration"] = {"fire_origin_in_bsd_px_rc": [int(oy0), int(ox0)], "nominal_px_rc": [round(nom[0]), round(nom[1])],
                       "peak_sigma": round(float(peak_sigma), 1),
                       "refined_offset_px_rc": [float(oy), float(ox)],
                       "refined_offset_um": [round(oy * BSD_UM, 2), round(ox * BSD_UM, 2)],
                       "r_stiffness_vs_bsd_nominal": round(float(r_nom), 3),
                       "r_stiffness_vs_bsd_refined": round(float(r_reg), 3)}
print("registration:", res["registration"])

# --- survey: find round domains in the BSD composition (dark and bright), and relief features ---
bg = ndi.median_filter(comp, 41)
dc = (comp - bg) / (1.4826 * np.median(np.abs(comp - bg)))
feats = []
for sign, kind in ((-1, "dark"), (1, "bright")):
    bl = blob_log(np.clip(sign * dc, 0, None) / 10.0, min_sigma=3, max_sigma=15, num_sigma=7, threshold=0.15)
    for y, x, s in bl:
        feats.append({"y": int(y), "x": int(x), "r_px": float(s * np.sqrt(2)), "bsd": kind})
for f in feats:
    rr = max(2, int(f["r_px"]))
    disk = (yy - f["y"]) ** 2 + (xx - f["x"]) ** 2 <= rr ** 2
    ring = ((yy - f["y"]) ** 2 + (xx - f["x"]) ** 2 <= (2 * rr + 4) ** 2) & ~((yy - f["y"]) ** 2 + (xx - f["x"]) ** 2 <= (rr + 3) ** 2)
    f["relief"] = float(asym[disk].max() / np.median(asym))           # quadrant asymmetry: relief
    f["se"] = float((se[disk].mean() - se[ring].mean()) / se.std())
    f["in_fire"] = bool(inside[disk].all())
    if f["in_fire"]:
        f["stiff_ratio"] = float(np.nanmedian(stiff_g[disk]) / np.nanmedian(stiff_g[ring]))
        f["adh_ratio"] = float(np.nanmedian(adh_g[disk]) / np.nanmedian(adh_g[ring]))
        f["height_nm"] = float((np.nanmedian(topo_g[disk]) - np.nanmedian(topo_g[ring])) * 1e3)
res["n_features"] = len(feats)

# --- does the fast BSD survey predict the mechanical class (FIRE)? ---
rel_thr = np.percentile([f["relief"] for f in feats], 75)
tab = {}
for f in feats:
    f["bsd_class"] = "relief" if f["relief"] > rel_thr else f["bsd"]
    if f["in_fire"]:
        key = f["bsd_class"]
        tab.setdefault(key, {"n": 0, "compliant": 0, "stiff_ratio": [], "adh_ratio": [], "height_nm": []})
        tab[key]["n"] += 1
        tab[key]["compliant"] += int(f["stiff_ratio"] < SOFT)
        tab[key]["stiff_ratio"].append(f["stiff_ratio"])
        tab[key]["adh_ratio"].append(f["adh_ratio"])
        tab[key]["height_nm"].append(f["height_nm"])
summ = {}
for k, v in tab.items():
    summ[k] = {"n_in_fire_field": v["n"], "compliant_fraction": round(v["compliant"] / v["n"], 2),
               "median_stiffness_ratio": round(float(np.median(v["stiff_ratio"])), 2),
               "median_adhesion_ratio": round(float(np.median(v["adh_ratio"])), 2),
               "median_height_nm": round(float(np.median(v["height_nm"])), 1)}
res["bsd_class_vs_fire"] = summ
print("BSD class -> FIRE:", summ)

# --- EDS: is there any elemental contrast between domains? (both polymers are C-H) ---
cube = np.load(D + "EDS/eds_spectral_cube_counts.npy")
E = np.load(D + "EDS/eds_spectral_energy_eV.npy")
ck = cube[:, :, (E > 200) & (E < 360)].sum(2)
si = cube[:, :, (E > 1660) & (E < 1820)].sum(2)
ok_ = cube[:, :, (E > 450) & (E < 600)].sum(2)
dark = np.zeros((90, 90), bool)
for f in feats:
    if f["bsd"] == "dark":
        dark[min(89, int(f["y"] / n * 90)), min(89, int(f["x"] / n * 90))] = True
eds = {}
for nm_, m_ in (("C_K", ck), ("O_K", ok_), ("Si_K", si)):
    a_, b_ = m_[dark], m_[~dark]
    eds[nm_] = {"counts_per_px_matrix": round(float(b_.mean()), 1),
                "domain_minus_matrix_in_sigma": round(float((a_.mean() - b_.mean()) / (b_.std() / np.sqrt(len(a_)))), 2)}
res["eds_domains_vs_matrix"] = eds
print("EDS:", eds)

# --- plan: compliant-domain candidates outside the FIRE field, ranked by BSD evidence ---
p_comp = {}
for k, v in summ.items():
    p_comp[k] = (tab[k]["compliant"] + 1) / (tab[k]["n"] + 2)                  # Laplace-smoothed
plan = []
for y0 in range(0, n - WIN + 1, WIN // 2):
    for x0 in range(0, n - WIN + 1, WIN // 2):
        inw = [f for f in feats if y0 <= f["y"] < y0 + WIN and x0 <= f["x"] < x0 + WIN]
        cov = inside[y0:y0 + WIN, x0:x0 + WIN].mean()
        expv = sum(p_comp.get(f["bsd_class"], 0.5) for f in inw)
        unc = sum(p_comp.get(f["bsd_class"], 0.5) * (1 - p_comp.get(f["bsd_class"], 0.5)) for f in inw)
        plan.append({"y0": y0, "x0": x0, "expected_compliant": expv, "sd": np.sqrt(unc), "fire_covered": cov,
                     "n_features": len(inw)})
plan = [p for p in plan if p["fire_covered"] < 0.05]
plan.sort(key=lambda p: -p["expected_compliant"])
picked = []
for p in plan:
    if all(abs(p["y0"] - q_["y0"]) >= WIN or abs(p["x0"] - q_["x0"]) >= WIN for q_ in picked):
        picked.append(p)
    if len(picked) == 3:
        break
res["plan_query"] = "Find compliant (soft) domains outside the mapped area; where should the next FIRE map go?"
res["plan"] = [{"rank": i + 1, "centre_px_rc": [p["y0"] + WIN // 2, p["x0"] + WIN // 2],
                "expected_compliant_domains": round(p["expected_compliant"], 1), "sd": round(float(p["sd"]), 1),
                "features": p["n_features"], "next_measurement": "FIRE map 5 um x 5 um"} for i, p in enumerate(picked)]
print("plan:", res["plan"])
json.dump(res, open(OUT, "w"), indent=1)
np.savez_compressed(OUT_NPZ, comp=comp.astype(np.float32), asym=asym.astype(np.float32),
                    stiff_g=stiff_g.astype(np.float32), inside=inside,
                    feats=np.array([[f["y"], f["x"], f["r_px"], {"dark": 0, "bright": 1, "relief": 2}[f["bsd_class"]],
                                     f.get("stiff_ratio", np.nan)] for f in feats]))
print("wrote", OUT)
