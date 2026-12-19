"""Old against calibrated curve quantities, and which phase is which (1.13). Needs calibrate.py and extract.py.
For every map: two classes by Otsu threshold on the calibrated in-contact slope (stiff / soft), then per class the medians of every quantity,
the sign of the stiffness-adhesion relation, the height of the stiff class in the topography, and large stiff areas against small round ones. The figure is made by figure.py."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forcelib'))
from fio import *; import feat, calib
from scipy.ndimage import label, median_filter
from scipy.stats import spearmanr
C = json.load(open(OUT + '/calib.json')); names = [short(f) for f in files()]

def otsu(v, nb=256):
    v = v[np.isfinite(v)]; h, e = np.histogram(v, nb); c = (e[1:] + e[:-1]) / 2; w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1); return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]
def flat_topo(t):
    t = t - np.median(t, 1, keepdims=True); return (t - np.median(t)) * 1e9          # line-median flattening, nm
med = lambda v, m: float(np.nanmedian(v[m]))
rows = []
print('k = spring constant; forces in nN = k * deflection. slope: 1 = rigid. Dissipation in aJ per cycle.')
for fi in range(7):
    z = np.load(OUT + '/feat_%d_0.npz' % fi); m = Map(files()[fi]); k = m.k; cal = C['use'][fi]
    sl = median_filter(z['slope'], 3); th = otsu(sl); stiff = sl > th; soft = ~stiff
    topo = flat_topo(z['topo']); lab, nl = label(stiff); sizes = np.bincount(lab.ravel()); big = np.isin(lab, np.where(sizes > 0.02 * lab.size)[0][1:] if nl else [])
    big &= stiff; small = stiff & ~big
    r_all = spearmanr(z['slope'].ravel()[::7], z['adh0'].ravel()[::7])[0]; col = np.broadcast_to(np.arange(512)[None], (512, 512))
    grad = [spearmanr(col[soft][::7], z[q][soft][::7])[0] for q in ('adh', 'adh0', 'rho', 'slope')]
    print('\nFILE %d %s  k %.3f N/m, calibration a %.3f phase %.2f deg (%s); Otsu threshold on the slope %.2f; stiff share %.1f %% (large areas %.1f %%, small %.1f %%)'
          % (fi, names[fi], k, cal['a'], cal['phi'], 'own hard areas' if cal['own'] else 'mean of the files with hard areas', th, 100 * stiff.mean(), 100 * big.mean(), 100 * small.mean()))
    print('   %-22s %10s %10s %10s %10s' % ('median of', 'whole map', 'soft', 'stiff', 'stiff/small'))
    for nm_, v in (('OLD loading slope rho', z['rho']), ('raw in-contact slope', z['rho_h']), ('CALIBRATED slope', z['slope']), ('phase vs free wave deg', z['phi_h']), ('stiffness N/m', z['kstor']), ('loss tangent (slope<0.9)', np.where(z['slope'] < 0.9, z['tand'], np.nan)),
                   ('OLD adhesion nN', z['adh'] * k), ('adhesion nN, new base', z['adh0'] * k), ('OLD peak force nN', z['peak'] * k), ('peak nN, new baseline', z['peak0'] * k), ('OLD dissipation aJ', z['diss']), ('dissipation raw axis', z['diss_raw']), ('dissipation CALIBRATED', z['diss_cal']),
                   ('force after pull-off nN', z['after'] * k), ('contact time samples', z['tcont']), ('pull-off sample', z['ioff']), ('topography nm', topo)):
        print('   %-22s %10.3f %10.3f %10.3f %10.3f' % (nm_, np.nanmedian(v), med(v, soft), med(v, stiff), med(v, small) if small.any() else np.nan))
    print('   rank correlation slope-adhesion over pixels %.2f; soft class more adhesive than stiff: %s (%.1f against %.1f nN); stiff class higher in topography by %.0f nm (small stiff areas: %.0f nm)'
          % (r_all, med(z['adh0'], soft) > med(z['adh0'], stiff), med(z['adh0'], soft) * k, med(z['adh0'], stiff) * k, med(topo, stiff) - med(topo, soft), (med(topo, small) - med(topo, soft)) if small.any() else np.nan))
    print('   left-right trend inside the soft class (rank correlation with the column): OLD adhesion %.2f, adhesion with height-linear baseline %.2f, OLD slope %.2f, calibrated slope %.2f' % tuple(grad))
    print('   negative dissipation (unphysical) share: old %.1f %%, raw axis %.1f %%, calibrated %.1f %%; pixels with the tip in contact over the whole fit window %.1f %%'
          % (100 * (z['diss'] < 0).mean(), 100 * (z['diss_raw'] < 0).mean(), 100 * (z['diss_cal'] < 0).mean(), 100 * z['inwin'].mean()))
    rows.append((fi, np.nanmedian(z['rho']), np.nanmedian(z['slope']), med(z['slope'], soft), med(z['slope'], stiff), med(z['adh0'], soft) * k, med(z['adh0'], stiff) * k, np.nanmedian(z['diss']), np.nanmedian(z['diss_cal']), med(z['tand'], soft), med(np.where(z['slope'] < 0.9, z['tand'], np.nan), stiff), 100 * stiff.mean()))
print('\nSUMMARY per file: old median rho | calibrated slope: whole map, soft, stiff | adhesion nN soft, stiff | dissipation old, calibrated (aJ) | loss tangent soft, stiff | stiff share %')
for r in rows: print('  file %d: %.2f | %.2f %.2f %.2f | %.1f %.1f | %.0f %.0f | %.2f %.2f | %.0f' % r)
