"""Numbers that describe one object, all from the fast images. Contrast is measured against a ring of ground around the object, in units of the scatter of the ground."""

import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from find import G, ground

NAMES = ["bsd", "se", "edge", "log_area", "elongation", "roundness", "slope", "height"]


def crop(m, pad):
    r, c = np.where(m)
    return np.s_[max(0, r.min() - pad) : r.max() + pad + 1, max(0, c.min() - pad) : c.max() + pad + 1]


def rings(m, busy, inner=3, wide=9):
    """Ground around an object, without the other objects when enough is left."""
    r = ndi.binary_dilation(m, iterations=inner + wide) & ~ndi.binary_dilation(m, iterations=inner)
    f = r & ~busy
    return f if f.sum() > 0.2 * r.sum() and f.sum() > 20 else r


def describe(O, d, X):
    I, se = G(d["I"], 1), G(d["se"], 1)
    sample = X["mask"]
    px = float(np.mean(d["px"]))
    sI, sS = ground(I[sample])[1], ground(se[sample])[1]
    gy, gx = np.gradient(I)
    grad = np.hypot(gx, gy)
    g0 = np.median(grad[sample])
    if d["q"]:
        q = d["q"]
        s = sum(q.values())
        U, V = G((q["ne"] + q["se"] - q["nw"] - q["sw"]) / s, 1), G((q["ne"] + q["sw"] - q["nw"] - q["se"]) / s, 1)
        U, V = (a - ndi.median_filter(a[::4, ::4], 25).repeat(4, 0).repeat(4, 1)[: a.shape[0], : a.shape[1]] for a in (U, V))
        W = np.hypot(U, V)
        W = W / np.median(W[sample])
    hb = d.get("hsaved")
    comp = X["comp"]
    maps = comp["maps"] if comp and comp["use"] else {}
    busy = np.zeros(I.shape, bool)
    for o in O:
        if o["kind"] in ("small", "grain", "spot", "void"):
            busy |= o["mask"]
    for o in O:
        big = o["kind"] in ("region", "mount", "body")
        M = o["mask"]
        pad = 14
        sl = crop(M, pad)
        m = M[sl]
        b = busy[sl] & ~m
        r = measure.regionprops(m.astype("u1"))[0]
        ring = rings(m, b) & sample[sl]
        rim = m ^ ndi.binary_erosion(m)
        ring = ring if ring.any() else ~m
        med = lambda a: float(np.median(a[sl][m]) - np.median(a[sl][ring]))
        y, x = ndi.center_of_mass(m)
        cs = med(I)
        f = dict(
            bsd=cs / sI,
            se=med(se) / sS,
            edge=float(grad[sl][rim].mean() / g0),
            log_area=float(np.log10(m.sum() * d["px"][0] * d["px"][1])),
            elongation=float(r.axis_major_length / max(1, r.axis_minor_length)),
            roundness=float(r.solidity),
            slope=float(np.percentile(W[sl][ndi.binary_dilation(m, iterations=2)], 90)) if d["q"] and not big else 0.0,
            height=1000 * med(hb) if hb is not None else 0.0,
        )
        o.update(
            features=f,
            x_um=(sl[1].start + x) * d["px"][0],
            y_um=(sl[0].start + y) * d["px"][1],
            area_um2=float(m.sum() * d["px"][0] * d["px"][1]),
            size_um=float(r.axis_minor_length * px),
            length_um=float(r.axis_major_length * px),
            elements={e: float(a[M].mean()) for e, a in maps.items()},
            element_contrast={e: med(a) for e, a in maps.items()},
            eds_seen=bool(maps) and X["seen"][M].mean() > 0.8,
        )
    return O
