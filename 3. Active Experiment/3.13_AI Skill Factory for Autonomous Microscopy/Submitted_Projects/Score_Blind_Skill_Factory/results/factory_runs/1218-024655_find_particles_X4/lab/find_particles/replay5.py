"""Gate by hull excess relative to the perimeter: cut only when (convex area - area) > exc_px * perimeter."""
import math, pickle, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from skimage.measure import regionprops
import replay2 as R
import replay4 as R4
mod = R.mod


def make_detect(neck=1.0, exc=None, sol=None, min_area=40, k=3.0, close_fine=4):
    def _detect(x, px, **kw):
        pxn = px * 1e9
        s = ndi.gaussian_filter(x, 1.0)
        r = s - ndi.gaussian_filter(s, 12)
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        dev = ndi.gaussian_filter(np.abs(r), 1.0)
        fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(dev > k * sig, iterations=close_fine)), iterations=1)
        fl, nf = ndi.label(fine)
        out = []
        if nf == 0:
            return out
        new = fl.copy(); nxt = nf + 1
        for rp in regionprops(fl):
            if rp.area < min_area:
                continue
            if exc is not None:
                if (rp.area_convex - rp.area) <= exc * rp.perimeter:
                    continue
            elif rp.solidity >= sol:
                continue
            sl = rp.slice
            blob = np.pad(fl[sl] == rp.label, 1)
            edt = ndi.distance_transform_edt(blob)
            mk, nm = ndi.label(h_maxima(edt, neck).astype(bool) & blob)
            if nm < 2:
                continue
            ws = watershed(-edt, mk, mask=blob)[1:-1, 1:-1]
            inner = blob[1:-1, 1:-1]
            view = new[sl]
            for pid in range(1, nm + 1):
                view[inner & (ws == pid)] = nxt; nxt += 1
        fl = new
        fsl = ndi.find_objects(fl)
        for kk, sl in enumerate(fsl, start=1):
            if sl is None:
                continue
            sub = fl[sl] == kk
            if sub.sum() < 6:
                continue
            r0, c0, area, L, W, dA, dark = mod._measure(sub, sl, r, sig, pxn)
            out.append((r0, c0, dA, L, W, dark))
        return out
    return _detect


R4.make_detect = make_detect
if __name__ == '__main__':
    R4.evaluate(int(sys.argv[1]), [('sol0.90 (written try3)', dict(sol=0.90)),
                                   ('excess/perimeter 0.6 px', dict(exc=0.6)),
                                   ('excess/perimeter 0.8 px', dict(exc=0.8)),
                                   ('excess/perimeter 1.0 px', dict(exc=1.0)),
                                   ('excess/perimeter 1.3 px', dict(exc=1.3))])
