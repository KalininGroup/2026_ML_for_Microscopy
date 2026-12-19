"""Brass Tasks 1 and 3: phase map from EDS, what SE/BSD/AFM see per phase, tile ranking for
"Cu-rich regions with notable relief -> where to measure roughness", validated against AFM on covered tiles."""
import json, numpy as np, tifffile as tf
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
exec(open("c1p22/brass_geom.py").read().split("# ---- slopes")[0])
A = np.load("c1p22/brass_afm_refined.npy"); amask = np.isfinite(A)
ratio = gaussian_filter(cu / (cu + zn), 6)
t = threshold_otsu(ratio); cu_rich = ratio > t
print("Cu/(Cu+Zn) Otsu threshold %.4f ; Cu-rich fraction %.2f ; ratio means: rich %.4f poor %.4f (relative step %.1f %%)" % (
    t, cu_rich.mean(), ratio[cu_rich].mean(), ratio[~cu_rich].mean(), 100 * (ratio[cu_rich].mean() / ratio[~cu_rich].mean() - 1)))
# ---- Task 1: contrast between phases per channel, relative to within-phase variability
def hpn(a, s=40):
    m = np.isfinite(a); f = np.where(m, a, 0); return np.where(m, f - gaussian_filter(f, s) / np.maximum(gaussian_filter(m.astype(float), s), 1e-6), np.nan)
sm = gaussian_filter
mid = np.zeros_like(cu_rich); mid[:, :] = True
edge = ~(np.abs(gaussian_filter(cu_rich.astype(float), 20) - 0.5) < 0.45)   # stay away from phase boundaries (>~20 px)
print("channel contrast between phases (smoothed 20 px, away from boundaries):")
for nm, im in (("SE", se), ("BSD sum", comp), ("BSD NE", NE), ("EDS Cu", cu), ("EDS Zn", zn)):
    g = gaussian_filter(np.nan_to_num(im, nan=np.nanmean(im)), 20)
    a, b = g[cu_rich & edge], g[~cu_rich & edge]
    d = (a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()))
    print("  %-8s mean step %.3f %%   effect size d = %.2f" % (nm, 100 * (a.mean() - b.mean()) / b.mean(), d))
# physical expectation: backscatter coefficient eta ~ -0.0254+0.016Z-1.86e-4Z^2+8.3e-7Z^3 (Reuter/Love-Scott), Cu 29 vs Zn 30
eta = lambda Z: -0.0254 + 0.016 * Z - 1.86e-4 * Z ** 2 + 8.3e-7 * Z ** 3
print("expected eta(Zn)/eta(Cu)-1 = %.1f %% (Z 29 vs 30; mean-Z shift between alpha and beta brass is < 1)" % (100 * (eta(30) / eta(29) - 1)))
# ---- relief proxy from BSD only: slope energy of the sum-normalised quadrant differences
Qn = [np.nan_to_num(q) / np.nan_to_num(NE + NW + SE + SW) * 1.0 for q in (NE, NW, SE, SW)]
dx = (Qn[0] + Qn[2]) - (Qn[1] + Qn[3]); dy = (Qn[0] + Qn[1]) - (Qn[2] + Qn[3])
slope_e = gaussian_filter(np.nan_to_num(np.hypot(dx, dy), nan=0.0, posinf=0.0), 3)
slope_e[~np.isfinite(NE + NW + SE + SW)] = np.nan   # the first rows of the BSD frame are NaN in the package
T = 100  # tile = 2.79 um
tiles = []
for i in range(0, 1000 - T + 1, T):
    for j in range(0, 1000 - T + 1, T):
        sl = (slice(i, i + T), slice(j, j + T)); cov = amask[sl].mean()
        r = dict(i=i, j=j, cu_rich=float(cu_rich[sl].mean()), bsd_relief=float(np.nanmean(slope_e[sl])), covered=float(cov))
        r["afm_rms_nm"] = float(1000 * np.nanstd(hpn(np.where(amask, A, np.nan), 40)[sl])) if cov > 0.9 else None
        tiles.append(r)
cov_t = [r for r in tiles if r["afm_rms_nm"] is not None]
x = np.array([r["bsd_relief"] for r in cov_t]); y = np.log(np.array([r["afm_rms_nm"] for r in cov_t]))
print("AFM-covered tiles: %d ; corr(BSD slope energy, log AFM rms) = %.2f" % (len(cov_t), np.corrcoef(x, y)[0, 1]))
# leave-one-out prediction of AFM roughness from BSD relief (log-linear)
pr = []
for k in range(len(x)):
    idx = np.arange(len(x)) != k; c = np.polyfit(x[idx], y[idx], 1); pr.append(np.polyval(c, x[k]))
pr = np.array(pr); print("LOO: AFM rms predicted within a factor %.2f (median |log err|, exp) ; Spearman = %.2f" % (np.exp(np.median(np.abs(pr - y))), __import__('scipy.stats').stats.spearmanr(pr, y)[0]))
c = np.polyfit(x, y, 1)
for r in tiles: r["pred_rms_nm"] = float(np.exp(np.polyval(c, r["bsd_relief"])))
# ---- Task 3 request: Cu-rich tiles with notable relief, rank, recommend uncovered ones for AFM
req = [r for r in tiles if r["cu_rich"] > 0.6]
req.sort(key=lambda r: -r["pred_rms_nm"])
print("\nCu-rich tiles (>60%% Cu-rich): %d of %d" % (len(req), len(tiles)))
print("rank  tile(i,j)   x,y um      Cu-rich  pred rms nm  AFM rms nm  AFM covered")
for k, r in enumerate(req[:8]):
    print("%3d  (%4d,%4d)  %5.1f,%5.1f   %.2f    %6.1f     %s     %.0f%%" % (k + 1, r["i"], r["j"], r["j"] * PX, r["i"] * PX, r["cu_rich"], r["pred_rms_nm"], "%.1f" % r["afm_rms_nm"] if r["afm_rms_nm"] else "  -  ", 100 * r["covered"]))
unc = [r for r in req if r["covered"] < 0.5][:3]
print("recommended new AFM windows (top uncovered Cu-rich tiles):", [(r["i"], r["j"], round(r["pred_rms_nm"], 1)) for r in unc])
json.dump(tiles, open("c1p22/brass_tiles.json", "w"))
