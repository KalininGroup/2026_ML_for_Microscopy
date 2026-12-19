"""Per needle: outline-region minor axis (nm) vs class (match / other / none), seed 405 stored tiles."""
import sys, math
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
sys.path.insert(0, "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/")
import l5_off as O
mod = O.mod
O.want = O.want & (np.abs(O.T[:, 0] - O.x0) <= 3000) & (np.abs(O.T[:, 1] - O.y0) <= 3000)


def rule(dets, fl, px, hi):
    r, valid = fl
    n = r.shape[0]
    hp = ndi.gaussian_filter(r, mod.EDGE_BAND_NM[0] / px) - ndi.gaussian_filter(r, mod.EDGE_BAND_NM[1] / px)
    se = max(1.5, 0.12 * hi / px)
    es = ndi.gaussian_filter(hp * hp, se)
    med = float(np.median(es[valid]))
    mad = 1.4826 * float(np.median(np.abs(es[valid] - med))) + 1e-12
    mask = ((es - med) / mad > mod.EDGE_Z) & valid
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
    lab = measure.label(mask, connectivity=2)
    info = {p.label: (p.axis_major_length * px / 1.1547, p.axis_minor_length * px / 1.1547 if False else p.axis_minor_length * px,
                      p.area * px * px) for p in measure.regionprops(lab)}
    out = []
    for f in dets:
        ix, iy = int(round(f[0])), int(round(f[1]))
        l_ = lab[iy, ix] if 0 <= iy < n and 0 <= ix < n else 0
        length = f[2] * (f[3] ** 2 / 1.5) ** (1.0 / 3.0)
        wdark = length / f[3]
        if l_ > 0:
            ext, wo, area = info[l_]
        else:
            ext, wo, area = 0.0, 0.0, 0.0
        out.append((f[0], f[1], f[2], (f[3], wo, ext, length, wdark), f[4]))
    return out, 0


mod._drop_needles_in_big_objects = rule
keep = O.pipeline()
cls = O.classify(keep)
print("returned", len(keep), O.f1(keep, cls))
rows = {"match": [], "other": [], "none": []}
for (c, j), k in zip(cls, keep):
    ae, wo, ext, length, wd = k[3]
    rows[c].append((k[2], ae, wo, ext, length, wd))
for c, v in rows.items():
    a = np.array(v)
    print(c, len(a))
    for name, ii in (("deq", 0), ("asp", 1), ("W_outline", 2), ("ext", 3), ("len", 4), ("w_dark", 5)):
        print("   %-10s pctl 10/25/50/75/90" % name, np.percentile(a[:, ii], [10, 25, 50, 75, 90]).round(1))
# a width cut sweep
for wcut in (20, 24, 28, 32, 36, 40, 50):
    sel = [k for k in keep if k[3][1] <= wcut]
    cl = O.classify(sel)
    print("W_o <=", wcut, len(sel), tuple(round(v, 3) for v in O.f1(sel, cl)))
