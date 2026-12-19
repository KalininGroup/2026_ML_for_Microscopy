"""Neck cut limited to compact blobs (moment aspect <= rod_max) on top of the solidity gate."""
import math, pickle, sys, time
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from skimage.measure import regionprops
import replay2 as R
mod = R.mod


def make_detect(neck=1.0, sol=0.90, rod_max=None, min_area=40, k=3.0, close_fine=4):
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
        if neck is not None:
            new = fl.copy(); nxt = nf + 1
            for rp in regionprops(fl):
                if rp.area < min_area or rp.solidity >= sol:
                    continue
                if rod_max is not None and rp.major_axis_length / max(rp.minor_axis_length, 1e-6) > rod_max:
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


def evaluate(seed, variants):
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
        res = mod._analyse(tiles, d['px'], 1024, x0, y0, par['size_nm'], par['aspect'], x_cal, 3.3, 1.0, [], True)
        found = [(v[0] + d['ox'], v[1] + d['oy']) for v in res['positions_nm']]
        used, tp = set(), 0
        for x, y in found:
            for i, p in enumerate(ps):
                if i not in used and math.hypot(p['x_nm'] - x, p['y_nm'] - y) <= 0.5 * p['equivalent_diameter_nm'] + 5:
                    used.add(i); tp += 1; break
        print('  %-34s found %3d matched %3d P %.2f R %.2f F1 %.3f | n_det %d [h=%.1f]' % (
            name, len(found), tp, tp / max(len(found), 1), tp / len(ps), 2 * tp / (len(found) + len(ps)), len(res['detections']),
            res['halo_nm_on_diameter']), flush=True)


if __name__ == '__main__':
    evaluate(int(sys.argv[1]), [('no neck (no coarse)', dict(neck=None)),
                                ('gated sol0.90 (written try3)', dict()),
                                ('gated sol0.90, compact only <=1.6', dict(rod_max=1.6)),
                                ('gated sol0.90, compact only <=1.3', dict(rod_max=1.3)),
                                ('gated sol0.85, compact only <=1.6', dict(sol=0.85, rod_max=1.6))])
