"""Offline replay of detection variants on saved tiles (development only; ground truth only judges the variants)."""
import importlib.util, math, pickle, sys, time
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
sys.path.insert(0, 'external/repo')
from mlm3 import skills as sk

B = 'results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/'
spec = importlib.util.spec_from_file_location("skill_try2", "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)


def make_detect(coarse=True, neck=None, k=3.0, close_fine=4, close_coarse=9, dark_au=-2.5, rod_asp=1.9, fine_open=1):
    def _detect(x, px, **kw):
        pxn = px * 1e9
        s = ndi.gaussian_filter(x, 1.0)
        r = s - ndi.gaussian_filter(s, 12)
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        dev = ndi.gaussian_filter(np.abs(r), 1.0)
        edge = dev > k * sig
        fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=fine_open)
        yy, xx = np.mgrid[-close_coarse:close_coarse + 1, -close_coarse:close_coarse + 1]
        disk = (yy * yy + xx * xx) <= close_coarse * close_coarse
        pad = close_coarse + 1
        cf = ndi.binary_closing(np.pad(fine, pad), structure=disk)[pad:-pad, pad:-pad]
        coarse_m = ndi.binary_opening(ndi.binary_fill_holes(cf), iterations=2)
        fl, nf = ndi.label(fine)
        if neck is not None and nf:
            edt = ndi.distance_transform_edt(fine)
            mx = h_maxima(edt, neck) & fine
            mk, nm = ndi.label(mx)
            # blobs without a marker keep their own label
            nomark = fine & ~ndi.binary_dilation(ndi.maximum_filter(mk, size=1) > 0, iterations=0)
            ws = watershed(-edt, mk, mask=fine)
            # blobs that got no marker
            lost = fine & (ws == 0)
            if lost.any():
                ll, nl = ndi.label(lost)
                ws = np.where(lost, ll + ws.max(), ws)
            fl = ws
            nf = int(fl.max())
        cl, nc = ndi.label(coarse_m)
        out = []
        if nf == 0:
            return out
        fsl = ndi.find_objects(fl)
        csl = ndi.find_objects(cl)
        members = {}
        for kk, sl in enumerate(fsl, start=1):
            if sl is None:
                continue
            sub = fl[sl] == kk
            c_ids = cl[sl][sub]
            c_id = int(np.bincount(c_ids).argmax()) if c_ids.size else 0
            members.setdefault(c_id, []).append(kk)
        for c_id, ks in members.items():
            if coarse and c_id > 0 and len(ks) >= 2:
                sl = csl[c_id - 1]
                sub = cl[sl] == c_id
                r0, c0, area, L, W, dA, dark = mod._measure(sub, sl, r, sig, pxn)
                if dark > dark_au and dA < 150:
                    asp = L / max(W, 1e-6)
                    if asp < rod_asp:
                        out.append((r0, c0, dA, L, W, dark))
                        continue
            for kk in ks:
                sl = fsl[kk - 1]
                sub = fl[sl] == kk
                if sub.sum() < 6:
                    continue
                r0, c0, area, L, W, dA, dark = mod._measure(sub, sl, r, sig, pxn)
                out.append((r0, c0, dA, L, W, dark))
        return out
    return _detect


def evaluate(seed, variants):
    d = pickle.load(open(B + 'exp2_seed%d.pkl' % seed, 'rb'))
    par = d['params']
    ps = [p for p in d['allp'] if par['size_nm'][0] <= p['equivalent_diameter_nm'] <= par['size_nm'][1]
          and par['aspect'][0] <= sk._aspect(p) <= par['aspect'][1]]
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
        # detection recall (any detection within tol)
        det = np.array([[q[0] + d['ox'], q[1] + d['oy']] for q in res['detections']])
        has = 0
        for p in ps:
            dd = np.hypot(det[:, 0] - p['x_nm'], det[:, 1] - p['y_nm'])
            if (dd <= 0.5 * p['equivalent_diameter_nm'] + 5).any():
                has += 1
        print('  %-28s found %3d matched %3d P %.2f R %.2f F1 %.3f | n_det %d, wanted-with-any-det %d/%d  [h=%.1f] %.1fs' % (
            name, len(found), tp, tp / max(len(found), 1), tp / len(ps), f1, len(det), has, len(ps), res['halo_nm_on_diameter'], time.time() - t0), flush=True)


if __name__ == '__main__':
    seed = int(sys.argv[1])
    which = sys.argv[2] if len(sys.argv) > 2 else 'a'
    V = {'a': [('baseline', dict()),
               ('no coarse merge', dict(coarse=False)),
               ('neck 1.5 + coarse', dict(neck=1.5)),
               ('neck 1.5 no coarse', dict(neck=1.5, coarse=False))],
         'b': [('neck 0.7 no coarse', dict(neck=0.7, coarse=False)),
               ('neck 1.0 no coarse', dict(neck=1.0, coarse=False)),
               ('neck 1.0 coarse', dict(neck=1.0)),
               ('neck 1.5 no coarse k2.5', dict(neck=1.5, coarse=False, k=2.5))]}[which]
    evaluate(seed, V)
