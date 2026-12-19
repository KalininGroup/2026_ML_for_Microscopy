"""One command per method: reads a file of curves, writes first touch, snap-in minimum, uncertainty and refusal.
Nanosurf WaveMode file, straight from the instrument:
    python predict.py --curves MAP.nhf --out OUT.npz [--grid 48] [--scan 0|1] [--height A,PHI]
It reads grid x grid pixels (--grid 0: every pixel), takes the height calibration as the report does (stored in the file, or known for the probe, or from the stiffest pixels; --height gives it by hand: factor, phase
in degrees) and writes maps (rows, columns) instead of lists, depth_nm = how far the tip still goes down after first touch, and the picture OUT.png.
Curves from any other source:
    python predict.py --method joint|fit|colleague|colleague_turn|marker|rov|lever|lever_published --curves IN.npz --out OUT.npz [--weights W.pt] [--lever slow|10khz|18khz] [--cpu 4]
IN.npz (numpy arrays; n curves of ONE lever and one free wave, p points per curve = one full drive period, evenly spaced, any p of 64 or more):
    x       (n, p)  deflection MINUS the stored free wave, nm, pushing the tip away from the surface = positive, pull towards it = negative; offset and slow tilt may be left in
    P       (p,)    free position of the tip, nm: height calibration factor x stored free wave, shifted by the stored delay; its lowest point is the turning point. Larger = farther from the surface
    fw      (p,)    optional: the stored free wave as recorded, nm (default: P). Only the colleague's own preparation uses it
    k       number  spring constant, N/m
    period  number  ringing period of the lever in points of THIS file = p x drive frequency / resonance frequency of the lever
OUT.npz (n,): first_touch and minimum in points of the input file (point 0 = first column), first_touch_nm and minimum_nm = P there (nm above the lowest free position), touch_sigma, minimum_sigma = uncertainty in points,
    refused = the method's own rule. A method without an output gives nan there.
What each method takes from the lever:
    joint   height scale, period, p (used as inputs of the network; trained on 14-60 points of 612 per ringing period, 128-612 points per curve, strokes of 25-460 nm)
    fit     height scale; period and damping are found in the curves themselves (needs a few hundred curves of the same lever), near `period`; searches only samples 130-303 of 612
    colleague    k; his own alignment finds the turning point from the largest push (median over the file); no height scale enters the positions. Trained on ringing periods of 28-50 of 612 samples
    colleague_turn   the same network, but the stored free wave is removed and the turning point is taken from P: judges the network alone (his alignment needs curves that are alike, as in one map)
    marker  which simple marker and which settings: weights/settings.json, chosen per lever on our development curves (settings.py); the lever is the one with the nearest ringing period unless --lever
            is given. No uncertainty, never refuses
    rov     ratio of variances (Gavara 2016), settings as for the marker; no uncertainty, never refuses
    lever   lever model after Morozov 2026, settings as for the marker (lever_published: his a0 = 0.5 nm); needs the way back; period and damping found in the curves like the fit; only first touch;
            refused = the model had no solution and the dip minimum is given
All work on 612 points per period inside (periodic cubic spline), as the file reader does. Lowest point of P: anywhere between 270 and 342 of 612; put other files in order with numpy.roll first."""
import argparse, json, multiprocessing as mp, os, numpy as np, torch, network

HERE = os.path.dirname(os.path.abspath(__file__)); LEVER = dict(slow='slow', **{'10khz': 'WM08 10kHz', '18khz': 'WM08 18kHz'})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument; A('--method', default='joint'); A('--curves', required=True); A('--out', required=True); A('--weights', default=''); A('--lever', default='', choices=['', *LEVER]); A('--cpu', type=int, default=4); A('--grid', type=int, default=48); A('--scan', type=int, default=0, choices=[0, 1]); A('--height', default=''); a = ap.parse_args(); torch.set_num_threads(a.cpu)
    if a.curves.lower().endswith('.nhf'): return from_nhf(a)
    import contestants as c
    D = np.load(a.curves); x = np.asarray(D['x'], np.float64); n, p = x.shape; P = np.asarray(D['P'], np.float64).ravel(); fw = np.asarray(D['fw'], np.float64).ravel() if 'fw' in D.files else P; assert len(P) == p and len(fw) == p, 'P and fw need one value per point'
    up = lambda v: v if p == 612 else (v @ network_spline(p).T); X, PP, FW = up(x).astype(np.float32), up(P[None])[0], up(fw[None])[0]; low = int(PP.argmin()); assert 270 <= low <= 342, 'lowest point of P at sample %d of 612: roll the file first' % low
    S = dict(name='file', x=X, P=np.broadcast_to(PP[None].astype(np.float32), (n, 612)), fw=FW, k=float(D['k']), period=np.full(n, float(D['period']) * 612 / p, np.float32), raw=np.full(n, p, np.float32), shift=306 - low)
    t, m, st, sm, no = run(a, c, S, X, n, p); at = lambda v: np.interp(np.nan_to_num(v), np.arange(612), PP - PP.min()) + 0 * v; np.savez(a.out, first_touch=t * p / 612, minimum=m * p / 612, first_touch_nm=at(t), minimum_nm=at(m), touch_sigma=st * p / 612, minimum_sigma=sm * p / 612, refused=no)
    print('%s: %d curves, refused %.0f %%, first touch at %.1f (median, points of the file), minimum at %.1f' % (a.method, n, 100 * no.mean(), np.nanmedian(t) * p / 612, np.nanmedian(m) * p / 612 if np.isfinite(m).any() else np.nan))


def run(a, c, S, X, n, p):
    """one method on the curves S -> first touch, minimum, their uncertainties (samples of 612), refused"""
    no = np.zeros(n, bool); nan = np.full(n, np.nan)
    if a.method == 'joint': w = a.weights or HERE + '/weights/A.pt'; lim = json.load(open(os.path.join(os.path.dirname(w), 'limits.json')))[os.path.basename(w)]['limit']; t, u, _ = c.run_joint(network.load(w), S); t, m, st, sm = t[:, 0], t[:, 1], u[:, 0], u[:, 1]; no = st > lim
    elif a.method in ('colleague', 'colleague_turn'): (t, m), (st, sm), no = c.run_colleague(c.colleague.load_ensemble(a.weights or HERE + '/weights/colleague_0842d56.pt'), S, a.method == 'colleague' or 'given')
    elif a.method == 'fit': t, st = c.run_fit(S, mp.get_context('fork').Pool(a.cpu)); m = sm = nan; no = st > 5
    elif a.method in ('marker', 'rov', 'lever', 'lever_published'):
        M = json.load(open(HERE + '/weights/settings.json')); n_ = LEVER[a.lever] if a.lever else min(M, key=lambda q: abs(M[q]['period_of_612'] - S['period'][0])); M = M[n_]; st = sm = nan; print('settings of the lever', n_)
        if a.method == 'marker': t, m = (c.run_marker(S, M[q]['marker']['name'], M[q]['marker']['settings']) for q in ('ft', 'sm'))
        elif a.method == 'rov': t, m = (c.rivals.rov(X, **M[q]['rov']['settings']) for q in ('ft', 'sm'))
        else: t, has = c.rivals.lever(X, S['P'], c.ring_of(S), **M['lever_model']['settings' if a.method == 'lever' else 'as_published']); m, no = nan, ~has
    else: raise SystemExit('unknown method')
    return t, m, st, sm, no


def from_nhf(a):
    """a whole map of Nanosurf: pixels on a grid, height calibration as in the report, joint network (or any other method), maps and a picture"""
    import contact_map as q; import report, matplotlib.pyplot as plt; W = []
    try: f = q.AnyMap(a.curves, a.scan)
    except q.NotWaveMode as e: raise SystemExit('%s cannot be used: %s' % (a.curves, e))
    if a.height: cal, src = dict(zip(('a', 'phi'), (float(v) for v in a.height.split(',')))), 'given by hand'
    else: cal, _, info = report.calibration(q.AnyMap(a.curves), W); src = info['source']
    C = q.curves(f, cal, a.grid); n = len(C['x']); p = f.nraw; shape = (len(C['iy']), len(C['ix'])); print('height factor %.3f, phase %.2f degrees (%s)' % (cal['a'], cal['phi'], src))
    for note in C['notes']: print('CAUTION:', note)
    if a.method == 'joint': T = q.touch(C, *q.load(a.weights))
    else:
        import contestants as c; S = dict(name='file', x=C['x'], P=np.broadcast_to(C['P'][None], (n, 612)), fw=C['fw'], k=C['k'], period=np.full(n, C['period'], np.float32), raw=np.full(n, p, np.float32), shift=306 - int(C['P'].argmin()))
        t, m, st, sm, no = run(a, c, S, C['x'], n, p); T = dict(first_touch=t, minimum=m, touch_sigma=st, minimum_sigma=sm, refused=no)
    unit = dict(first_touch=p / 612, minimum=p / 612, touch_sigma=p / 612, minimum_sigma=p / 612); np.savez(a.out, rows=C['iy'], columns=C['ix'], points=p, **{k: (v * unit.get(k, 1) if v.dtype != bool else v).reshape(shape) for k, v in T.items()})
    print('%s: %d x %d pixels of %s, refused %.1f %%, first touch at %.1f (median, points of %d per curve)' % (a.method, *shape, f.name, 100 * T['refused'].mean(), np.nanmedian(T['first_touch']) * p / 612, p))
    if a.method != 'joint': return
    d = T['depth_nm']; deep = d > np.median(d); fig, ax = plt.subplots(1, 2, figsize=(11, 4.8)); q.draw_map(ax[0], C, T, f.size_um, f.size_um * f.npix / f.ny); q.draw_curves(ax[1], C, T, [('deeper half of the map', 'C0', deep), ('other half', 'C3', ~deep)]); fig.tight_layout()
    png = os.path.splitext(a.out)[0] + '.png'; fig.savefig(png, dpi=90); print('wrote', a.out, 'and', png)


def network_spline(p):
    import lever_sim; return lever_sim.spline_matrix(p).astype(np.float64)


if __name__ == '__main__': main()
