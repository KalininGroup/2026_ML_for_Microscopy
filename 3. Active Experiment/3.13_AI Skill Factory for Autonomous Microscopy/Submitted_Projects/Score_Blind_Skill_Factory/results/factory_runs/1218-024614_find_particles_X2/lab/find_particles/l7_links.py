"""Loop7: inspect the phase-correlation surfaces of neighbour pairs of a stored raster (development only)."""
import sys, pickle, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skl7', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + 'l7_%s.pkl' % sys.argv[2], 'rb'))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in D['tiles']]
idx = {t['ij']: k for k, t in enumerate(tiles)}
print('n tiles', len(tiles), 'step px', 2104.55 / (D['px'] * 1e9))


def peaks(a, b, ntop=6):
    fa = np.fft.fft2(a - a.mean()); fb = np.fft.fft2(b - b.mean())
    r = fb * np.conj(fa); r /= np.abs(r) + 1e-9
    c = np.real(np.fft.ifft2(r)); c = ndi.gaussian_filter(c, 1.0, mode='wrap')
    n0, n1 = c.shape
    sd = c.std()
    mx = ndi.maximum_filter(c, size=7, mode='wrap')
    cand = np.argwhere((c == mx) & (c > 0))
    vals = c[cand[:, 0], cand[:, 1]]
    o = np.argsort(vals)[::-1][:ntop]
    out = []
    for q in o:
        i, j = cand[q]
        si = i if i < n0 // 2 else i - n0
        sj = j if j < n1 // 2 else j - n1
        # best alias by ncc
        best = max(((mod._ncc_overlap(a, b, (ci, cj)), ci, cj) for ci in (si, si + (n0 if si < 0 else -n0)) for cj in (sj, sj + (n1 if sj < 0 else -n1))))
        out.append((vals[q] / sd, int(si), int(sj), best[0], best[1], best[2]))
    return out, c[0, 0] / sd


for k, t in enumerate(tiles):
    i, j = t['ij']
    for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
        if nb in idx:
            pk, z = peaks(t['x'], tiles[idx[nb]]['x'])
            print('link', t['ij'], '->', nb, 'zero-shift peak %.1f sd' % z)
            for p in pk[:4]:
                print('    pk %.1f sd  shift(%d,%d)  best alias ncc %.2f at (%d,%d)' % p)
