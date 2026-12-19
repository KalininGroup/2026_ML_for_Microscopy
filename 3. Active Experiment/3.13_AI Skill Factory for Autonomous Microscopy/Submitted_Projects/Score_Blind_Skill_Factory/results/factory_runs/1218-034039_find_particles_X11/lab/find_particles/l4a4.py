"""Relative-threshold (fraction of each blob's own peak darkness) area as size measure; truth only for evaluation."""
import sys, math
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4h import *

key = sys.argv[1] if len(sys.argv) > 1 else "U13000"
a = Z[key]
lit = S._lit_mask(a)
r = np.where(lit, S._prep(a), 0.0)
sm = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
g = ndi.gaussian_filter(r, sm)
gl = g[lit]
sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
mask = ndi.binary_fill_holes(ndi.binary_closing((g < -3 * sg) & lit, structure=morphology.disk(2)))
lab = measure.label(mask)
props = measure.regionprops(lab)
iso = np.ones(len(P), bool)
for i in np.where(inner)[0]:
    d = np.hypot(tcol - tcol[i], trow - trow[i]) * px
    iso[i] = ((d < 80) & inner).sum() == 1
rows = []
for pr in props:
    if pr.area < 8:
        continue
    cy, cx = pr.centroid
    d = np.hypot(tcol - cx, trow - cy) * px
    d[~inner] = 1e9
    i = int(np.argmin(d))
    if d[i] > 0.5 * P[i, 2] + 5 or P[i, 3] > 1.6 or not iso[i]:
        continue
    cc = pr.coords
    gv = g[cc[:, 0], cc[:, 1]]
    pk = gv.min()
    out = [P[i, 2], 2 * math.sqrt(pr.area / math.pi) * px, pr.solidity]
    for fr in (0.25, 0.4, 0.5, 0.6):
        m2 = np.zeros_like(mask)
        m2[cc[:, 0], cc[:, 1]] = gv < fr * pk
        out.append(2 * math.sqrt(max(m2.sum(), 1) / math.pi) * px)
    # flux-weighted: sum of darkness / peak darkness = effective area
    out.append(2 * math.sqrt(max((gv / pk).sum(), 1) / math.pi) * px)
    rows.append(out)
R = np.array(rows)
names = ["A3sig", "A.25pk", "A.40pk", "A.50pk", "A.60pk", "flux/pk"]
print(key, "sm", sm, "isolated matched comps", len(R))
bins = [5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 60]
print("true d    n   " + "  ".join("%-12s" % n for n in names))
for lo_, hi_ in zip(bins[:-1], bins[1:]):
    s = (R[:, 0] >= lo_) & (R[:, 0] < hi_)
    if s.sum() == 0:
        continue
    print("%2d-%2d  %3d   " % (lo_, hi_, s.sum()) + "  ".join("%4.1f(%4.1f-%4.1f)" % (np.median(R[s, 1 + 1 + k]) if False else np.median(R[s, c]), np.percentile(R[s, c], 10), np.percentile(R[s, c], 90)) for k, c in enumerate([1, 3, 4, 5, 6, 7])))
