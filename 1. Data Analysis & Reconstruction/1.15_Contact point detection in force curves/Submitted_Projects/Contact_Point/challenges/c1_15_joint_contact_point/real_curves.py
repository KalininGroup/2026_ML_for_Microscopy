"""Curves of real maps on a regular grid of pixels, the same places in both scans (the displacement between the scans is found from the topography): deflection minus free wave (nm), free position (nm, height calibration of the file; for the slow lever, whose
file holds none, the one estimated in 1.13), raw counts, topography (nm). Usage: python real_curves.py OUT.npz FILE.nhf [...]   (needs the folders of 1.13 and 1.13-15 next to this one, or C115_OURS)"""
import os, sys, numpy as np
CH = os.environ.get('C115_OURS', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [CH + '/c1_13_15_wavemode_report', CH + '/c1_13_force_segmentation/forcelib', CH + '/c1_15_contact_point']
from reader import AnyMap; import calib, feat


def pixel_shift(a, b):
    """how many pixels the second scan is displaced along the line (-12 to 12), from the topography; the older scripts took the same pixel number in both scans"""
    a, b = (v - np.median(v, 1, keepdims=True) for v in (a, b)); n = a.shape[1]; return min(range(-12, 13), key=lambda d: np.std(a[:, 15:-15] - b[:, 15 + d:n - 15 + d]))


def load(path, grid=48):
    out = {}; dx = pixel_shift(*(AnyMap(path, seg).topo for seg in (0, 1)))
    for seg in (0, 1):
        m = AnyMap(path, seg); slow = m.nraw == 612; cal = dict(a=1.1, phi=-3.) if slow else dict(a=m.stored_a, phi=m.stored_phi); ry, rx = [np.unique(np.linspace(0, n - 1, grid).astype(int)) for n in (m.npix, m.nx)]; rx = np.clip(rx + dx * seg, 0, m.nx - 1)
        raw = np.concatenate([m.curves[r * m.nx * m.nraw:(r + 1) * m.nx * m.nraw].reshape(m.nx, m.nraw)[rx] for r in ry]); fw = m.fw * m.nm_per_count; x = feat.to_x(np.concatenate([m.rows(r, r + 1)[0][rx] for r in ry]), m)[1]
        out['topo%d' % seg] = (np.full(len(ry) * len(rx), np.nan) if m.topo is None else m.topo[np.ix_(ry, rx)].ravel()).astype(np.float32); out['topomap%d' % seg] = np.zeros((1, 1)) if m.topo is None else m.topo.astype(np.float32); out['x%d' % seg] = x.astype(np.float32); out['raw%d' % seg] = raw
    soft = calib.harmonic(feat.corrected(out['x0'])[0], fw)[0] / cal['a']; med = np.median(calib.harmonic(feat.corrected(out['x0'])[0], fw)[0] / cal['a'])
    return dict(out, shift_px=dx, P=calib.position(fw, cal), fw=fw.astype(np.float32), slope=soft.astype(np.float32), k=m.k, nm=m.nm_per_count, period=612 * m.freq / float(m.attrs['spm_probe_calibration_resonance_frequency']), nraw=m.nraw, grid=grid, a=cal['a'], phi=cal['phi'])


if __name__ == '__main__':
    d = {}
    for i, f in enumerate(sys.argv[2:]): q = load(f); d.update({'%d_%s' % (i, k): v for k, v in q.items()}); d['%d_name' % i] = os.path.basename(f); print(os.path.basename(f), q['x0'].shape, 'slope', np.percentile(q['slope'], [5, 25, 50, 75, 95]).round(2), 'period %.1f' % q['period'])
    np.savez(sys.argv[1], **d)
