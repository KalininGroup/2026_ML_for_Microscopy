"""1.14: one rule for both probes, and the error of the rebuilt curve itself.
For each map, 4,000 random curves are thinned (dropped samples, a low-pass filter first, or an average over the step), rebuilt with the periodic cubic spline and compared with the full curve.
Yardstick: the typical (median) change of adhesion, slope and energy loss between the two scans of the same pixel.
Rule:  no quantity may move by more than its yardstick in more than 5 % of the pixels. Also printed: the looser rule "the median error is below the yardstick".
Dropped samples are tried from 4 different starting points of the grid, because the result depends on where the kept samples fall; the worst one counts.
Usage: python points_needed.py slow|10kHz|18kHz ...   (slow lever maps 1 and 6 = the test maps of run_recon.py; the two WM0.8PTD files in the folder WM08_DATA)   -> results/points_needed.json, results/curves.npz"""
import glob, json, os, sys, numpy as np
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CH + '/c1_13_15_wavemode_report')
from reader import AnyMap, NPTS
from fio import files, OUT, ROOT
import feat, calib, run_recon
from scipy.interpolate import CubicSpline
from scipy.signal import firwin
np.seterr(all='ignore'); HERE = os.path.dirname(os.path.abspath(__file__)); KEYS = ('adhesion_nN', 'slope', 'dissipation_aJ'); P = lambda *a: print(*a, flush=True)
WM08 = os.environ.get('WM08_DATA', ROOT + '/../1.13-15_wm08')


def lowpass(R, s, how='filter'):
    """the anti-alias filter of run_recon.py (or its average over s samples) on the p stored points, circular (a curve is one period)"""
    p = R.shape[1]; h = firwin(20 * s + 1, 1.0 / s, window='hamming') if how == 'filter' else (np.ones(s) if s % 2 else np.r_[.5, np.ones(s - 1), .5]) / s; k = np.zeros(p); np.add.at(k, (np.arange(len(h)) - len(h) // 2) % p, h)
    return np.fft.irfft(np.fft.rfft(R.astype(np.float32), axis=1) * np.fft.rfft(k), p, axis=1)

def rebuild(y, k, p, at):
    """periodic cubic spline through the kept samples k of p, read at the positions `at` (in samples)"""
    e = 4; return CubicSpline(np.r_[k[-e:] - p, k, k[:e] + p], np.concatenate([y[:, -e:], y, y[:, :e]], 1).astype(float), axis=1)(at)

def thin(R, s, how='drop', off=0):
    p = R.shape[1]; k = np.arange(off, p, s); R = R if how == 'drop' else lowpass(R, s, how)
    return rebuild(R[:, k], k, p, np.arange(NPTS) / NPTS * p).astype(np.float32)


def jobs(names):
    F = files()
    for n in names:
        if n == 'slow':
            for i in (1, 6): yield 'slow lever, map %d' % i, F[i], calib.load(OUT, i)
        else:
            f = glob.glob(WM08 + '/**/*WM0.8PTD*%s.nhf' % dict([('10kHz', '10kHz'), ('18kHz', 'SP0.06')])[n], recursive=True)[0]; m = AnyMap(f); yield 'WM0.8PTD, %s' % n.replace('kHz', ' kHz'), f, dict(a=m.stored_a, phi=m.stored_phi)


def main():
    out, keep = {}, {}
    for name, path, cal in jobs(sys.argv[1:] or ['slow', '10kHz', '18kHz']):
        rng = np.random.default_rng(14); R = []; m = AnyMap(path); rows = np.sort(rng.choice(m.npix, 60, replace=False)); pick = None
        for seg in (0, 1):
            q = AnyMap(path, seg); w = q.nx * q.nraw; c = np.concatenate([q.curves[r * w:(r + 1) * w].reshape(-1, q.nraw) for r in rows]); pick = rng.choice(len(c), 4000, replace=False) if pick is None else pick; R.append(c[pick])
        Q = lambda Y: run_recon.quantities(feat.to_x(Y, m)[1], m, cal); full, back = thin(R[0], 1), thin(R[1], 1); q0, qb = Q(full), Q(back); rms = lambda a, b: np.sqrt(((a - b) ** 2).mean(1)) * m.nm_per_count
        yard = {k: float(np.nanmedian(np.abs(q0[k] - qb[k]))) for k in KEYS}; st = lambda v: [float(np.median(v)), float(np.percentile(v, 95)), float(v.max())]
        out[name] = r = dict(points=m.nraw, yardstick=yard, curve_change_between_scans_nm=st(rms(full, back)), rows=[]); P('\n%s: %d points per curve, yardstick %s; curve change between the two scans %.2f nm rms (95 %%: %.2f)' % (name, m.nraw, {k: round(v, 4) for k, v in yard.items()}, *r['curve_change_between_scans_nm'][:2]))
        for s in ((4, 6, 8, 9, 10, 11, 12, 14, 16, 32) if m.nraw > 400 else (2, 3, 4, 5, 6, 8)):
            for how in ('drop', 'filter', 'mean'):
                tries = []
                for off in (range(0, s, max(1, s // 4)) if how == 'drop' else (0,)):
                    y = thin(R[0], s, how, off); q = Q(y); e = rms(y, full); d = {k: np.abs(q[k] - q0[k]) for k in KEYS}
                    tries.append(dict(start=off, curve_nm=st(e), median={k: float(np.nanmedian(d[k])) for k in KEYS}, above={k: float(np.nanmean(d[k] > yard[k])) for k in KEYS}))
                    if off == 0: ok = np.argsort(e); keep.update({'%s|%d|%s|%s' % (name, s, how, t): feat.to_x(np.stack([full[j], y[j]]), m)[1] for t, j in (('typical', ok[len(ok) // 2]), ('worst', ok[-1]))}); keep['%s|%d|%s|err' % (name, s, how)] = np.array([e[ok[len(ok) // 2]], e[ok[-1]]])
                a = {k: max(t['above'][k] for t in tries) for k in KEYS}; md = {k: max(t['median'][k] for t in tries) for k in KEYS}; row = dict(step=s, kept=int(np.ceil(m.nraw / s)), recording=how, tries=tries, worst_above=a, worst_median=md, passes=max(a.values()) <= .05, passes_median=all(md[k] <= yard[k] for k in KEYS)); r['rows'].append(row)
                P('  1 in %2d %-6s curve error %.3f / %.3f / %.2f nm (median, 95 %%, worst) | worst start: median error %s | pixels above the yardstick %s | rule %s, median rule %s' % (s, how, *tries[0]['curve_nm'], ' '.join('%.4f' % md[k] for k in KEYS), ' '.join('%.1f%%' % (100 * a[k]) for k in KEYS), 'passed' if row['passes'] else 'FAILED', 'passed' if row['passes_median'] else 'FAILED'))
    os.makedirs(HERE + '/results', exist_ok=True); json.dump(out, open(HERE + '/results/points_needed.json', 'w'), indent=1); np.savez_compressed(HERE + '/results/curves.npz', **{k: v.astype(np.float32) for k, v in keep.items()})


if __name__ == '__main__': main()
