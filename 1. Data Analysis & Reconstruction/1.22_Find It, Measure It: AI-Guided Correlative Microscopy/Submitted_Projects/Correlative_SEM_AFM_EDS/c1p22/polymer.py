"""Polymer (PS/LDPE): register AFM/FIRE to BSD/SE, segment domains in two independent modalities, compare."""
import sys, numpy as np
sys.path.insert(0, "c1p22"); from common import *
from scipy.ndimage import affine_transform, label, binary_erosion, binary_opening, gaussian_filter
from skimage.filters import threshold_otsu
area = sys.argv[1]  # fine | broad
sub = "fine_area" if area == "fine" else "broad_area"
L = lambda name: load(f"{sub}/SEM_BSD_AFM/{name}.tif")[0]
sfx = "" if area == "fine" else "_broad"
comp = L("bsd_composition" + sfx); se = L("sem_se_7p5kV" if area == "fine" else "sem_se_broad")
hsfs = L("bsd_height_shape_from_shading" if area == "fine" else "bsd_height_broad")
stiff = L("fire_stiffness_trace"); adh = L("fire_adhesion_trace")
topo = L("afm_topography_trace_processed" if area == "fine" else "afm_topography_trace")
mask = np.load(find(f"{sub}/SEM_BSD_AFM/" + ("afm_nominal_overlap_mask.npy" if area == "fine" else "broad_area_afm_nominal_overlap_mask.npy"))) > 0
ys, xs = np.nonzero(mask); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
print(area, "nominal AFM footprint on SEM grid: x %d-%d y %d-%d (%.0f%% of frame)" % (x0, x1, y0, y1, 100 * mask.mean()))
s0 = (x1 - x0 + 1) / 500.0
fin = lambda a: np.where(np.isfinite(a), a, np.nanmedian(a))
ref = -hpn(fin(gaussian_filter(comp, 2)), 40)            # BSD composition: domains dark in the picture -> positive
mov = -hpn(gaussian_filter(np.log(stiff), 1), 20)         # soft domains dark in stiffness -> positive


if area == "broad":  # the feature is a large (tens of um) step: register height-like channels at coarse scale, wider search
    ref = hpn(fin(gaussian_filter(hsfs, 3)), 150)
    mov = hpn(gaussian_filter(topo, 3), 60)
    SEARCH, SCALES = 160, (0.8, 0.88, 0.96, 1.04, 1.12, 1.2, 1.28)
else:
    SEARCH, SCALES = 80, (0.94, 1.0, 1.06)


def warp(a, dx, dy, s, order=1):
    # SEM pixel p samples AFM pixel (p - origin)/s ; origin = nominal top-left + shift
    M = np.eye(2) / s
    off = -np.array([y0 + dy, x0 + dx]) / s
    return affine_transform(a, M, offset=off, order=order, cval=np.nan, output_shape=(1000, 1000), mode="constant", prefilter=False) if False else affine_transform(np.nan_to_num(a), M, offset=off, order=order, cval=0.0, output_shape=(1000, 1000))


def wmask(dx, dy, s):
    return warp(np.ones((500, 500)), dx, dy, s) > 0.99


def score(dx, dy, s):
    m = binary_erosion(wmask(dx, dy, s), iterations=10)
    if m.sum() < 5e4: return -1
    a = warp(mov, dx, dy, s)
    return ncc(a, ref, m)


b = (score(0, 0, s0), 0, 0, s0); print("nominal-registration NCC(stiffness vs BSD composition) = %.3f" % b[0])
for dx in range(-SEARCH, SEARCH + 1, 8):
    for dy in range(-SEARCH, SEARCH + 1, 8):
        for s in [s0 * q for q in SCALES]:
            v = score(dx, dy, s)
            if v > b[0]: b = (v, dx, dy, s)
for it in range(3):
    v0, dx0, dy0, sc0 = b
    for ddx in np.linspace(-6, 6, 7) / (it + 1):
        for ddy in np.linspace(-6, 6, 7) / (it + 1):
            for ss in (sc0 * (1 - 0.01 / (it + 1)), sc0, sc0 * (1 + 0.01 / (it + 1))):
                v = score(dx0 + ddx, dy0 + ddy, ss)
                if v > b[0]: b = (v, dx0 + ddx, dy0 + ddy, ss)
v, DX, DY, S = b
print("refined: NCC %.3f shift (%.1f, %.1f) px, scale %.3f (nominal %.3f)" % (v, DX, DY, S, s0))
M = binary_erosion(wmask(DX, DY, S), iterations=10)
R = {n: warp(a, DX, DY, S) for n, a in (("stiff", stiff), ("adh", adh), ("topo", topo), ("lstiff", np.log(stiff)))}
for k in R: R[k] = np.where(M, R[k], np.nan)
cf = fin(comp)
print("\nregistered-frame correlations (background-removed, sigma 20 px; n = %d px)" % M.sum())
cm = M & np.isfinite(comp)
pairs = [("BSD comp vs log stiffness", cf, R["lstiff"]), ("BSD comp vs adhesion", cf, R["adh"]), ("BSD comp vs AFM topo", cf, R["topo"]),
         ("BSD SfS height vs AFM topo", fin(hsfs), R["topo"]), ("SE vs log stiffness", se, R["lstiff"]), ("SE vs AFM topo", se, R["topo"])]
for nm, a, bb in pairs:
    print("  %-28s r = %.3f" % (nm, ncc(hpn(a, 20), hpn(bb, 20), cm & np.isfinite(hpn(bb, 20)))))
# ---- domains: segment in stiffness (soft) and BSD composition (dark) independently, compare (Dice)
g = gaussian_filter(np.nan_to_num(R["lstiff"], nan=np.nanmedian(R["lstiff"])), 2)
t1 = threshold_otsu(g[M]); dom_f = (g < t1) & M
bs = hpn(gaussian_filter(cf, 2), 60); t2 = threshold_otsu(bs[cm]); dom_b = (bs < t2) & cm
dom_f = binary_opening(dom_f, iterations=2); dom_b = binary_opening(dom_b, iterations=2)
both = M & cm; dice = 2 * (dom_f & dom_b & both).sum() / ((dom_f & both).sum() + (dom_b & both).sum())
print("\ndomain fraction: stiffness-based %.3f, BSD-based %.3f ; Dice agreement %.3f" % ((dom_f & both).sum() / both.sum(), (dom_b & both).sum() / both.sum(), dice))
lab, n = label(dom_f & binary_erosion(M, iterations=5))
um_px = None
rows = []
for k in range(1, n + 1):
    q = lab == k; a = q.sum()
    if a < 80: continue
    ring = binary_erosion(np.ones_like(q), iterations=1) & (gaussian_filter(q.astype(float), 6) > 0.02) & ~(gaussian_filter(q.astype(float), 2) > 0.3) & M
    rows.append(dict(area_px=int(a), stiff=float(np.nanmean(R["stiff"][q])), stiff_ring=float(np.nanmean(R["stiff"][ring])), adh=float(np.nanmean(R["adh"][q])), adh_ring=float(np.nanmean(R["adh"][ring])),
                     dh_nm=float(1000 * (np.nanmean(R["topo"][q]) - np.nanmean(R["topo"][ring]))), comp_dark=float(np.nanmean(cf[q]) - np.nanmean(cf[ring])), cy=float(np.nonzero(q)[0].mean()), cx=float(np.nonzero(q)[1].mean())))
print("domains (>=80 px) in registered AFM field: %d" % len(rows))
if rows:
    for key, nm in (("stiff", "stiffness nN/um"), ("adh", "adhesion nN"), ("dh_nm", "height vs ring nm"), ("comp_dark", "BSD comp vs ring")):
        v_ = np.array([r[key] for r in rows]); print("  %-20s median %.4g  IQR %.4g-%.4g" % (nm, np.median(v_), *np.percentile(v_, [25, 75])))
    print("  stiffness domain/ring ratio median %.2f ; adhesion domain/ring median %.2f" % (np.median([r["stiff"] / r["stiff_ring"] for r in rows]), np.median([r["adh"] / r["adh_ring"] for r in rows])))
    print("  corr(domain area, height-vs-ring) = %.2f" % np.corrcoef([r["area_px"] for r in rows], [r["dh_nm"] for r in rows])[0, 1])
import json; json.dump(rows, open(f"c1p22/polymer_{area}_domains.json", "w"))
if area == "fine":   # accelerating-voltage dependence of domain visibility in SE
    se15 = L("sem_se_15kV")
    for nm, im in (("SE 7.5 kV", se), ("SE 15 kV", se15), ("BSD comp", cf)):
        gg = gaussian_filter(np.nan_to_num(im, nan=np.nanmean(im)), 2); a, bb = gg[dom_f & both], gg[~dom_f & both]
        print("  contrast of stiffness-defined domains in %-9s d = %.2f" % (nm, (a.mean() - bb.mean()) / np.sqrt(0.5 * (a.var() + bb.var()))))
