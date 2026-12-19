"""Gated neck cut: only blobs with solidity < SOL are split at necks (rods and other convex blobs stay whole)."""
import math, sys, time
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from skimage.measure import regionprops
import replay2 as R
mod = R.mod


def make_detect(neck=1.5, sol=0.90, k=3.0, min_area=40, close_fine=4):
    def _detect(x, px, **kw):
        pxn = px * 1e9
        s = ndi.gaussian_filter(x, 1.0)
        r = s - ndi.gaussian_filter(s, 12)
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        dev = ndi.gaussian_filter(np.abs(r), 1.0)
        edge = dev > k * sig
        fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)
        fl, nf = ndi.label(fine)
        out = []
        if nf == 0:
            return out
        if neck is not None:
            edt = ndi.distance_transform_edt(fine)
            mk, nm = ndi.label(h_maxima(edt, neck) & fine)
            ws = watershed(-edt, mk, mask=fine)
            nxt = nf + 1
            new = fl.copy()
            for rp in regionprops(fl):
                if rp.area >= min_area and rp.solidity < sol:
                    sl = rp.slice
                    blob = fl[sl] == rp.label
                    parts = np.unique(ws[sl][blob])
                    parts = parts[parts > 0]
                    if len(parts) >= 2:
                        for pid in parts:
                            sel = blob & (ws[sl] == pid)
                            new[sl][sel] = nxt
                            nxt += 1
            fl = new
            nf = int(fl.max())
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


def evaluate(seed, variants):
    import pickle
    d = pickle.load(open(R.B + 'exp2_seed%d.pkl' % seed, 'rb'))
    par = d['params']
    ps = [p for p in d['allp'] if par['size_nm'][0] <= p['equivalent_diameter_nm'] <= par['size_nm'][1]
          and par['aspect'][0] <= R.sk._aspect(p) <= par['aspect'][1]]
    tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d['tiles']]
    x_cal = d['x_cal'].astype(np.float64)
    x0, y0 = d['x0y0']
    print('seed', seed, par, 'true', len(ps), flush=True)
    for name, kw in variants:
        mod._detect = make_detect(**kw)
        t0 = time.time()
        res = mod._analyse(tiles, d['px'], 1024, x0, y0, par['size_nm'], par['aspect'], x_cal, 3.3, 1.0, [], True)
        found = [(v[0] + d['ox'], v[1] + d['oy']) for v in res['positions_nm']]
        used, tp = set(), 0
        for x, y in found:
            for i, p in enumerate(ps):
                if i not in used and math.hypot(p['x_nm'] - x, p['y_nm'] - y) <= 0.5 * p['equivalent_diameter_nm'] + 5:
                    used.add(i); tp += 1; break
        f1 = 2 * tp / (len(found) + len(ps))
        print('  %-30s found %3d matched %3d P %.2f R %.2f F1 %.3f | n_det %d  [h=%.1f] %.1fs' % (
            name, len(found), tp, tp / max(len(found), 1), tp / len(ps), f1, len(res['detections']), res['halo_nm_on_diameter'], time.time() - t0), flush=True)


if __name__ == '__main__':
    seed = int(sys.argv[1]); which = sys.argv[2]
    V = {'a': [('no neck (no coarse)', dict(neck=None)),
               ('gated 1.5 sol0.90', dict(neck=1.5, sol=0.90)),
               ('gated 1.0 sol0.90', dict(neck=1.0, sol=0.90)),
               ('gated 1.5 sol0.95', dict(neck=1.5, sol=0.95))],
         'b': [('gated 0.7 sol0.90', dict(neck=0.7, sol=0.90)),
               ('gated 1.0 sol0.95', dict(neck=1.0, sol=0.95)),
               ('gated 1.5 sol0.85', dict(neck=1.5, sol=0.85)),
               ('no neck k2.5', dict(neck=None, k=2.5))]}[which]
    evaluate(seed, V)
