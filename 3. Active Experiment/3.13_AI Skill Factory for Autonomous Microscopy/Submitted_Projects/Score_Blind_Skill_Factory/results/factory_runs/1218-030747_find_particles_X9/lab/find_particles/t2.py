import sys, math, time
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
import h

CACHE = {}


def flat(d, px):
    k = d.ctypes.data
    if k not in CACHE:
        CACHE[k] = h.prev._flat(d, px)
    return CACHE[k]


def make_edge(T=5.0, se_frac=0.12, lo_f=0.9, hi_f=1.1, band=(0.8, 3.0)):
    def edge_detect(d, px, lo, hi, asp, stats):
        n = d.shape[0]
        r, valid = flat(d, px)
        hp = ndi.gaussian_filter(r, band[0]) - ndi.gaussian_filter(r, band[1])
        inval = ndi.binary_dilation(~valid, iterations=4)
        e = hp * hp
        se = max(1.5, se_frac * lo / px)
        es = ndi.gaussian_filter(e, se)
        med = np.median(es[valid])
        mad = 1.4826 * np.median(np.abs(es[valid] - med)) + 1e-12
        z = (es - med) / mad
        mask = (z > T) & valid
        mask = ndi.binary_closing(mask, iterations=2)
        mask = ndi.binary_fill_holes(mask)
        lab = measure.label(mask, connectivity=2)
        out = []
        for p in measure.regionprops(lab):
            r0, c0, r1, c1 = p.bbox
            if r0 <= 0 or c0 <= 0 or r1 >= n or c1 >= n:
                continue
            if inval[p.slice][p.image].any():
                continue
            A = p.area * px * px
            deq = 2 * math.sqrt(A / math.pi)
            el = p.axis_major_length / max(p.axis_minor_length, 1e-6)
            cy, cx = p.centroid
            if el > 2.0:
                continue
            if deq < lo_f * lo or deq > hi_f * hi:
                continue
            out.append((cx, cy, deq, el, min(cx, cy, n - 1 - cx, n - 1 - cy)))
        return out
    return edge_detect


if __name__ == "__main__":
    seed = int(sys.argv[1])
    t0 = time.time()
    for T in (4.0, 6.0, 9.0):
        for sef in (0.12, 0.2):
            print("T", T, "se_frac", sef, end="  ")
            h.evaluate(seed, make_edge(T=T, se_frac=sef))
    print("time", time.time() - t0)
