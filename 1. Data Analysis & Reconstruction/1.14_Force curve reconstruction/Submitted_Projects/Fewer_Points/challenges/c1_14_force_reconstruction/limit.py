"""1.14: where does the cubic spline stop working, and is the limit the ringing of the cantilever? Same test on two instruments' worth of data:
the two test maps of run_recon.py (ringing near 77 kHz, 612 points per curve) and the SBS-PS example map of Nanosurf's own Python package (another sample,
another probe, ringing near 420 kHz, 150 points per curve). Prediction to test: it fails when the sampling step is longer than half a ringing period.
Usage: python limit.py SBS-PS_example_data.nhf   -> limit.json in FORCE_OUT, and the figure c114.png (with recon_place.json of run_recon.py)"""
import json, os, sys, numpy as np
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CH + '/c1_13_15_wavemode_report')
from reader import AnyMap, NPTS
from fio import files, OUT
import feat, calib, run_recon
from scipy.interpolate import CubicSpline
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warn = np.seterr(all='ignore'); rng = np.random.default_rng(0)


def thin(R, s):
    """keep every s-th of the p stored points (no filter), periodic cubic spline back to 612"""
    p = R.shape[1]; k = np.arange(0, p, s); e = 4; t = np.concatenate([k[-e:] - p, k, k[:e] + p]) / p; y = R[:, np.concatenate([k[-e:], k, k[:e]])].astype(float)
    return CubicSpline(t, y, axis=1)(np.arange(NPTS) / NPTS).astype(np.float32)


def curves(path, n=4000):
    """the same n pixels in both scans, as stored (no interpolation)"""
    out = []; m = AnyMap(path); rows = np.sort(rng.choice(m.npix, min(60, m.npix), replace=False)); pick = None
    for seg in (0, 1):
        q = AnyMap(path, seg); w = q.nx * q.nraw; R = np.concatenate([q.curves[r * w:(r + 1) * w].reshape(-1, q.nraw) for r in rows])
        if pick is None: pick = rng.choice(len(R), min(n, len(R)), replace=False)
        out.append(R[pick])
    return m, out


res = []
F = files(); JOBS = [(F[1], calib.load(OUT, 1), 'PS-LDPE, map 1'), (F[6], calib.load(OUT, 6), 'PS-LDPE, map 6'), (sys.argv[1], dict(a=0.877, phi=-1.96), 'SBS-PS (other sample and probe)')]
for path, cal, name in JOBS:
    m, (A, B) = curves(path); Q = lambda R, s: run_recon.quantities(feat.to_x(thin(R, s), m)[1], m, cal); q0, qb = Q(A, 1), Q(B, 1); f0 = float(m.attrs['spm_probe_calibration_resonance_frequency'])
    # ringing period measured on the curves: highest spectral peak above 5 x the drive, in the part after the pull-off
    x = feat.to_x(thin(A, 1), m)[1]; seg = x[:, 470:612]; seg = seg - np.stack([np.polyval(np.polyfit(np.arange(142), r, 2), np.arange(142)) for r in seg[:800]]).mean(0) if len(seg) else seg
    S = (np.abs(np.fft.rfft((seg - seg.mean(1, keepdims=True)) * np.hanning(142), 4096, axis=1)) ** 2).mean(0); fr = np.fft.rfftfreq(4096) * NPTS; ring = fr[np.argmax(S * (fr > 8))]          # in cycles per drive period
    half = m.nraw / ring / 2; print('%s: %d points per curve, resonance in the file %.0f kHz = %.1f per drive period, measured ringing %.1f; predicted limit: 1 point in %.1f' % (name, m.nraw, f0 / 1e3, f0 / m.freq, ring, half), flush=True)
    rep = {k: float(np.nanmedian(np.abs(q0[k] - qb[k]))) for k in q0}
    for s in ([2, 4, 8, 12, 14, 16, 18, 20, 22, 24, 28, 32] if m.nraw == 612 else [2, 3, 4, 5, 6]):
        q = Q(A, s); r = dict(map=name, step=s, points=int(np.ceil(m.nraw / s)), of_limit=s / half, rmse=float(np.sqrt(((feat.to_x(thin(A, s), m)[1] - x) ** 2).mean())), **{k: float(np.nanmedian(np.abs(q[k] - q0[k]))) for k in q0}, repeat=rep); res.append(r)
        print('   1 in %2d (%3d points, %.2f of the limit): rmse %.3f nm | error / forward-backward change: slope %.4f / %.4f, adhesion %.3f / %.3f nN, dissipation %.2f / %.2f aJ' % (s, r['points'], r['of_limit'], r['rmse'], r['slope'], rep['slope'], r['adhesion_nN'], rep['adhesion_nN'], r['dissipation_aJ'], rep['dissipation_aJ']), flush=True)
json.dump(res, open(OUT + '/limit.json', 'w'), indent=1)

D = json.load(open(OUT + '/recon_place.json')); get = lambda s, a, n, f: next(r for r in D['rows'] if (r['step'], r['recording'], r['method'], r['map']) == (s, a, n, f)); ST = sorted({r['step'] for r in D['rows']})
fig, ax = plt.subplots(1, 3, figsize=(16, 4.7))
for a, (k, t, u) in zip(ax, (('adhesion_nN', 'Adhesion', 'nN'), ('slope', 'In-contact slope', '1 = rigid'))):
    for (acq, n, c, mk, lb) in (('drop', 'cubic spline', 'C0', 'o-', 'spline, samples dropped'), ('filter', 'cubic spline', 'C1', 's-', 'spline, anti-alias filter'), ('mean', 'cubic spline', 'C2', '^:', 'spline, averaging digitiser'), ('filter', 'CNN', 'C3', 'D--', 'network, anti-alias filter')):
        a.plot(ST, [np.mean([get(s, acq, n, f)[k][0] for f in (1, 6)]) for s in ST], mk, color=c, label=lb)
    a.axhline(np.mean([D['repeat'][str(f)][k] for f in (1, 6)]), color='0.4', ls='--'); a.text(4.1, np.mean([D['repeat'][str(f)][k] for f in (1, 6)]) * 1.1, 'change between the two scans', color='0.3', fontsize=9)
    a.set_xscale('log', base=2); a.set_yscale('log'); a.set_xticks(ST, ['1 in %d' % s for s in ST]); a.set_xlabel('points kept'); a.set_ylabel('median error (%s)' % u); a.set_title(t + ': error against the full curve'); a.legend(fontsize=8, loc='lower right')
for n, c in zip([j[2] for j in JOBS], ('C0', 'C1', 'C3')): r = [q for q in res if q['map'] == n]; ax[2].plot([q['of_limit'] for q in r], [q['adhesion_nN'] / q['repeat']['adhesion_nN'] for q in r], 'o-', color=c, label=n)
ax[2].axvline(1, color='k', lw=1); ax[2].axhline(1, color='0.4', ls='--'); ax[2].set_yscale('log'); ax[2].set_xlabel('sampling step / half a ringing period'); ax[2].set_ylabel('adhesion error / change between scans'); ax[2].set_title('Where the spline stops, two samples'); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.dirname(os.path.abspath(__file__)) + '/c114.png', dpi=75)
