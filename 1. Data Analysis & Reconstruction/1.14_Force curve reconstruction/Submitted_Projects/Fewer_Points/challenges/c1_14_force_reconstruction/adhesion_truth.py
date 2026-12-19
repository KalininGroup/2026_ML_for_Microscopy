"""1.14: is the adhesion read from 1 point in 8 right, or only equal to the adhesion read from the full curve? The stored curves cannot say, so here the
true tip force is known: 6,000 curves of the simulator of 1.15 (real free waves, noise and ringing included), read exactly as the real ones.
  true      largest pulling force on the tip during the way back (adhesion and drag of the contact)
  static    adhesion put into the simulation, what a very slow measurement would give
  reading   spring constant x (deflection - free wave), largest pulling value: the instrument maker's formula, quasi-static
  + lever   the same, after adding the inertia and damping of the lever (equation of motion, ringing period 38.5 samples, quality factor 15)
Usage: python adhesion_truth.py [vdw | cone | noextra]   (1 minute, prints and writes adhesion_truth_<law>.json in FORCE_OUT)"""
import json
from run_recon import *
import sim
LAW = sys.argv[1] if len(sys.argv) > 1 else 'exp'          # another law of the simulator: vdw, cone or noextra
fws = np.stack([Map(f).fw * Map(f).nm_per_count for f in files()]).astype(np.float32); S = sim.simulate(np.random.default_rng(5), 6000, 'all', fws, law=LAW); p = S['p']; k = p['k']; i = np.arange(NPTS)[None]
turn = 306; true = -np.where(i > turn, S['Ftot'], 0).min(1); static = p['A'] if LAW == 'noextra' else p['Aret']; soft = p['E'] < 0.05; OK = static > 2
print('%d curves with a static adhesion above 2 nN, %d of them on soft samples (below 50 MPa)' % (OK.sum(), (OK & soft).sum()))


def reading(x, lever=False):
    """adhesion (nN) as in ../c1_13_force_segmentation/forcelib/feat.py: baseline linear in the free wave on samples 30-147, 9-sample mean, minimum after the force peak"""
    fb = S['fw'] - S['fw'][:, 30:147].mean(1, keepdims=True); y = x - x[:, 30:147].mean(1, keepdims=True); y = y - ((y[:, 30:147] * fb[:, 30:147]).sum(1) / (fb[:, 30:147] ** 2).sum(1))[:, None] * fb
    y = feat.smooth(y, 9)
    if lever: w0 = 2 * np.pi / methods.PRING; v = np.gradient(y, axis=1); y = y + v / (w0 * methods.QRING) + np.gradient(v, axis=1) / w0 ** 2
    ip = y[:, 150:386].argmax(1) + 150; return -np.minimum(np.where(i > ip[:, None], y, np.inf).min(1), 0) * k


full = reading(S['x']); out = {}; show = lambda v, m: '%+.2f nN (%+.0f %%), median |error| %.2f, 90th percentile %.2f' % (np.median(v[m]), 100 * np.median((v / true)[m]), np.median(np.abs(v[m])), np.percentile(np.abs(v[m]), 90))
cases = {'full curve': full, 'full curve + lever': reading(S['x'], True)}
for s in (4, 8, 16):
    for acq in ACQ: cases['1 in %d, %s' % (s, acq)] = reading(interp(record(S['x'], s, acq), known(s), 'cubic'))
for nm_, m in (('soft', OK & soft), ('stiffer', OK & ~soft)):
    print('\n%s: median true pull-off force %.1f nN, static %.1f nN. Error against the TRUE force; last column: change against the full-curve reading' % (nm_, np.median(true[m]), np.median(static[m])))
    for c, v in cases.items():
        out[nm_ + ', ' + c] = dict(error=float(np.median((v - true)[m])), rel=float(np.median(((v - true) / true)[m])), abs=float(np.median(np.abs(v - true)[m])), static=float(np.median((v / static)[m])), vs_full=float(np.median(np.abs(v - full)[m])))
        print('  %-20s %s | reading / static %.2f | %.3f nN, 99th percentile %.2f' % (c, show(v - true, m), np.median((v / static)[m]), np.median(np.abs(v - full)[m]), np.percentile(np.abs(v - full)[m], 99)))
    r = [np.corrcoef(np.argsort(np.argsort(v[m])), np.argsort(np.argsort(true[m])))[0, 1] for v in (full, cases['1 in 8, filter'])]; print('  rank correlation with the true force: full %.3f, 1 in 8 filtered %.3f' % tuple(r))
json.dump(out, open(OUT + '/adhesion_truth_%s.json' % LAW, 'w'), indent=1)
