"""Brass: Task 2 (BSD quadrants -> slope/height vs AFM) and Task 1 (composition vs relief) with explicit numbers."""
import json, numpy as np, tifffile as tf
from scipy.ndimage import gaussian_filter, zoom

B = "1p22/data/Brass/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass/"
S = B + "SEM_BSD_AFM/"
rd = lambda p: tf.imread(p).astype(float)
NE, NW, SE, SW = (rd(S + f"bsd_{q}.tif") for q in ("NE", "NW", "SE", "SW"))
se = rd(S + "sem_secondary_electron.tif")
comp = rd(S + "composition_processed.tif")
hsfs = rd(S + "height_shape_from_shading_processed.tif")
afm = np.load(S + "afm_height_trace_processed_feature_aligned_to_sem.npy")
afm_r = np.load(S + "afm_height_retrace_processed_feature_aligned_to_sem.npy")
cu = np.load(B + "EDS/eds_Cu_map_on_sem_grid.npy"); zn = np.load(B + "EDS/eds_Zn_map_on_sem_grid.npy")
PX = 27.8688 / 1000  # um per SEM/BSD pixel
valid = np.isfinite(afm) & np.isfinite(NE) & np.isfinite(hsfs)
print("valid overlap px", valid.sum(), "= %.0f um2" % (valid.sum() * PX * PX))


def hp(a, s):  # remove long-wavelength background (s in px) ; NaN-safe
    m = np.isfinite(a); f = np.where(m, a, 0.0)
    return f - gaussian_filter(f, s) / np.maximum(gaussian_filter(m.astype(float), s), 1e-6)


def corr(a, b, m):
    a, b = a[m], b[m]
    return float(np.corrcoef(a, b)[0, 1])


# ---- slopes from quadrants (sign-agnostic: report |r|; two orientations tried)
gx_b = (NE + SE) - (NW + SW); gy_b = (NE + NW) - (SE + SW)
sm = 6  # ~0.17 um smoothing: AFM native pixel is 48 nm, BSD noise is high
afm_s = gaussian_filter(np.where(np.isfinite(afm), afm, np.nanmean(afm)), sm)
gy_a, gx_a = np.gradient(afm_s, PX)          # um/um (dimensionless slope)
m = valid
# erode the mask so the filters do not see the NaN border
from scipy.ndimage import binary_erosion
m = binary_erosion(valid, iterations=40)
res = {}
for nm, (bx, by) in {"x=E-W,y=N-S": (gx_b, gy_b), "swapped": (gy_b, gx_b)}.items():
    bxs, bys = gaussian_filter(bx, sm), gaussian_filter(by, sm)
    res[nm] = dict(rxx=corr(bxs, gx_a, m), ryy=corr(bys, gy_a, m), rxy=corr(bxs, gy_a, m), ryx=corr(bys, gx_a, m))
for k, v in res.items(): print("slope corr", k, {a: round(b, 3) for a, b in v.items()})
# height from the saved SfS vs AFM (plane + background removed)
for s in (60, 120):
    print("saved SfS height vs AFM, bg-removed sigma %d px: r = %.3f" % (s, corr(hp(hsfs, s), hp(afm, s), m)))
    print("   BSD composition vs AFM height          : r = %.3f" % corr(hp(comp, s), hp(afm, s), m))
    print("   SE vs AFM height                       : r = %.3f" % corr(hp(se, s), hp(afm, s), m))
print("trace vs retrace AFM (aligned) r = %.3f" % corr(hp(afm, 60), hp(afm_r, 60), m))
print("saved SfS amplitude: p2-p98 %.3f um ; AFM p2-p98 %.3f um" % tuple(np.subtract(*np.percentile(a[m], [98, 2])) for a in (hsfs, afm)))
# composition vs EDS (coarse 90x90 map: smooth BSD to the EDS resolution, ~0.44 um/px)
f = 16
cs = gaussian_filter(np.where(np.isfinite(comp), comp, np.nanmean(comp)), f)
mm = np.isfinite(comp)
for nm, e in (("Cu", cu), ("Zn", zn), ("Cu/(Cu+Zn)", cu / (cu + zn))):
    print("BSD composition vs EDS", nm, "r = %.3f" % corr(cs, gaussian_filter(e, 2), mm))
    print("SE vs EDS", nm, "r = %.3f" % corr(gaussian_filter(se, f), gaussian_filter(e, 2), mm))
