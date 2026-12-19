"""Nb3Sn wire, 60 um field: phases from EDS (unsupervised), what SE and AFM see per phase, nested-20um consistency."""
import sys, json, numpy as np
sys.path.insert(0, "c1p22"); from common import *
from scipy.ndimage import gaussian_filter, zoom, affine_transform, binary_erosion
from sklearn.cluster import KMeans
D = "Superconducting_Wire/**/AFM_SEM_EDS/"
g = lambda n: load(D.replace("Superconducting_Wire/**/", "Superconducting_Wire/**/") + n + ".tif")
se4, jse = g("se_60um_4000px"); se = se4.reshape(1000, 4, 1000, 4).mean((1, 3))
E = {el: g(f"eds_{el}_60um_1000px")[0] for el in ("Cu", "Nb", "Sn", "Ta")}
a60, ja = g("afm_topography_retrace_60um_500px"); a20, j20 = g("afm_topography_retrace_20um_500px"); ph20 = g("afm_phase_retrace_20um_500px")[0]
for n, j in (("SE", jse), ("AFM60", ja), ("AFM20", j20)):
    print(n, "scan um", j["scan_width_um"], "origin", round(j["region_origin_x_um"], 2), round(j["region_origin_y_um"], 2))
print("EDS stored max", {k: round(float(v.max()), 3) for k, v in E.items()}, "means", {k: round(float(v.mean()), 3) for k, v in E.items()})
je = json.load(open(find("eds_Cu_60um_1000px.json"))); print("EDS origin", je["region_origin_x_um"], je["region_origin_y_um"])
# ---- AFM60 -> SE/EDS grid: same width (60 um) -> scale 2 (500 -> 1000 px); refine shift only
dx0 = (ja["region_origin_x_um"] - je["region_origin_x_um"]) / 0.06; dy0 = (ja["region_origin_y_um"] - je["region_origin_y_um"]) / 0.06
print("nominal AFM60 offset on the 1000 px grid: (%.1f, %.1f) px" % (dx0, dy0))
a60u = np.kron(a60, np.ones((2, 2)))
ref = hpn(gaussian_filter(se, 2), 40)
def sh(a, dx, dy): return affine_transform(a, np.eye(2), offset=-np.array([dy, dx]), order=1, mode="nearest")
cand = []
mov = hpn(gaussian_filter(a60u, 2), 40)
def sc(dx, dy):
    m = np.zeros((1000, 1000), bool); m[60:-60, 60:-60] = True
    return ncc(sh(mov, dx, dy), ref, m)
print("nominal-registration NCC(AFM, SE) = %.3f ; (-AFM, SE) = %.3f" % (sc(dx0, dy0), -sc(dx0, dy0)))
best = (-9, 0, 0)
for dx in range(-60, 61, 6):
    for dy in range(-60, 61, 6):
        for sign in (1, -1):
            v = sign * sc(dx, dy)
            if v > best[0]: best = (v, dx, dy, sign)
print("refined shift (%d, %d) px (~%.1f um), signed NCC %.3f (sign %d)" % (best[1], best[2], 0.06 * np.hypot(best[1], best[2]), best[0], best[3]))
A = sh(np.where(True, a60u, 0), best[1], best[2]); Am = np.zeros((1000, 1000), bool); Am[60:-60, 60:-60] = True
# ---- phases from EDS
X = np.stack([gaussian_filter(E[k], 2).ravel() for k in ("Cu", "Nb", "Sn", "Ta")], 1)
Xn = (X - X.mean(0)) / X.std(0)
res = []
for k in (2, 3, 4, 5):
    km = KMeans(k, n_init=5, random_state=0).fit(Xn[::7]); lab = km.predict(Xn)
    from sklearn.metrics import silhouette_score
    res.append((k, silhouette_score(Xn[::50], lab[::50]), lab, km))
    print("k=%d silhouette %.3f" % (k, res[-1][1]))
K, s_, lab, km = max(res, key=lambda r: r[1] if r[0] >= 3 else -1)  # at least 3 phases expected (Cu matrix, Nb, Nb3Sn / Ta)
lab = lab.reshape(1000, 1000); print("chosen k = %d" % K)
names = ("Cu", "Nb", "Sn", "Ta")
for c in range(K):
    q = lab == c; cen = [float(E[n][q].mean()) for n in names]
    top = names[int(np.argmax((np.array(cen) - np.array([E[n].mean() for n in names])) / np.array([E[n].std() for n in names])))]
    print("  cluster %d: area %.1f %%  mean Cu/Nb/Sn/Ta = %s  -> dominated by %s" % (c, 100 * q.mean(), np.round(cen, 3), top))
# ---- what SE and AFM see in each phase, and relief across boundaries
gm = Am & binary_erosion(np.ones((1000, 1000), bool), iterations=1)
Ah = hpn(np.where(Am, A, np.nan), 100)
sge = hpn(gaussian_filter(se, 2), 100)
print("\nper-cluster mean SE (high-passed), AFM height (high-passed, nm), AFM rms roughness at 2 um scale (nm):")
rough = np.sqrt(np.maximum(gaussian_filter(np.nan_to_num(Ah) ** 2, 20) - gaussian_filter(np.nan_to_num(Ah), 20) ** 2, 0))
for c in range(K):
    q = (lab == c) & Am
    print("  cluster %d: SE %.4f  height %.1f nm  roughness %.1f nm" % (c, np.nanmean(sge[q]), 1000 * np.nanmean(Ah[q]), 1000 * np.nanmean(rough[q])))
# variance of SE explained by composition vs relief
Xc = np.stack([gaussian_filter(E[n], 2)[Am] for n in names] + [np.ones(Am.sum())], 1)
y = sge[Am]; ok = np.isfinite(y)
w = np.linalg.lstsq(Xc[ok], y[ok], rcond=None)[0]; r2c = 1 - ((y[ok] - Xc[ok] @ w) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
gy, gx = np.gradient(gaussian_filter(np.where(Am, A, 0), 3)); gs = np.hypot(gx, gy)[Am]
Xr = np.c_[Xc, hpn(np.where(Am, A, np.nan), 100)[Am], gs]
w2 = np.linalg.lstsq(Xr[ok], y[ok], rcond=None)[0]; r2r = 1 - ((y[ok] - Xr[ok] @ w2) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
print("SE variance explained (R2, same data): EDS only %.2f ; EDS + AFM height + AFM slope %.2f" % (r2c, r2r))
# ---- nested 20 um AFM: consistent roughness across scales
a60r = a60 - gaussian_filter(a60, 60)
def rms_at(a, pxum, scale_um):
    s = scale_um / pxum / 2.355
    h = gaussian_filter(a, s) - gaussian_filter(a, 4 * s); return h.std()
for sc_um in (0.5, 1.0, 2.0):
    print("AFM roughness band %.1f-%.1f um: 60 um scan %.1f nm (px %.0f nm) ; 20 um scan %.1f nm (px %.0f nm)" % (sc_um, 4 * sc_um, 1000 * rms_at(a60, 0.12, sc_um), 120, 1000 * rms_at(a20, 0.04, sc_um), 40))
# phase map of nested field vs topography
print("AFM20 phase (rad): std %.2f ; corr(phase, topography high-passed) = %.2f" % (ph20.std(), np.corrcoef(hpn(ph20, 30).ravel(), hpn(a20, 30).ravel())[0, 1]))
np.save("c1p22/wire_clusters.npy", lab)
