"""Discs found by the program (../c1_13_15_wavemode_report/objects.py) against discs counted by eye in windows chosen by a fixed rule (discs_by_eye.json, which holds the rule, the windows and every mark).
For comparison the same count for the global slope threshold and, if segment.py has been run, for the mixture with two classes. One disc = one mark: centre within 4 pixels or within the radius.
Also: how many discs of the whole map are found again in the backward scan, what the fibres are, and how the slope of a disc depends on its size.
Usage: python count_discs.py SBS-PS_10kHz.nhf SBS-PS_SP0.06.nhf [SBS-PS_example_data.nhf]   (the 7 PS-LDPE files are taken from FORCE_DATA; 2-3 minutes). Writes results/disc_count.json and .txt, FORCE_OUT/regions_N.npz for figure.py"""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE + '/../c1_13_15_wavemode_report', HERE + '/forcelib']
import report, regions, objects
from reader import AnyMap
from fio import files, OUT
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
BY_EYE = json.load(open(HERE + '/discs_by_eye.json')); SECOND = json.load(open(HERE + '/discs_second_reading.json')); lines = []


def say(s): lines.append(s); print(s, flush=True)

def match(found, marks):
    """one to one, nearest pairs first -> indices of the found discs and of the marks that have a partner"""
    P = sorted((np.hypot(f['x'] - x, f['y'] - y), a, b) for a, f in enumerate(found) for b, (x, y) in enumerate(marks) if np.hypot(f['x'] - x, f['y'] - y) <= max(4, f['radius'])); A, B = set(), set()
    for _, a, b in P:
        if a not in A and b not in B: A.add(a); B.add(b)
    return A, B

def count(found, i, dx=0):
    """marked, found, invented (no mark there), on a doubtful mark; dx: marks moved by dx pixels inside the window, to see how many agree by chance"""
    r = np.zeros(4, int); T = BY_EYE['maps'][str(i)]['tile']
    for w in BY_EYE['maps'][str(i)]['windows']:
        y0, x0 = w['y'], w['x']; C = [((x - x0 + dx) % T + x0, y) for x, y in w['clear']]; A, B = match(found, C); rest = [f for a, f in enumerate(found) if a not in A and y0 <= f['y'] < y0 + T and x0 <= f['x'] < x0 + T]
        d = sum(any(np.hypot(f['x'] - x, f['y'] - y) <= max(4, f['radius']) for x, y in w['doubtful']) for f in rest); r += [len(C), len(B), len(rest) - d, d]
    return [int(v) for v in r]

def pieces(mask):
    """connected pieces of a class map as discs; the large flat areas are left out"""
    return [dict(y=p.centroid[0], x=p.centroid[1], radius=float(np.sqrt(p.area / np.pi))) for p in regionprops(label(mask)) if p.area <= objects.FLAT * mask.size]


def stand_out(v, marks, large, rng):
    """share (%) of the marks, and of 2000 random places of the soft part, whose 3 x 3 mean stands more than 2 spreads above the soft part around (19 x 19 pixels); spread and middle are those of the random places"""
    u = ndi.uniform_filter(v, 3); P = np.argwhere(~large); P = P[rng.choice(len(P), 2000)][:, ::-1]
    def g(X): return np.array([u[y, x] - np.median(v[max(0, y - 9):y + 10, max(0, x - 9):x + 10][~large[max(0, y - 9):y + 10, max(0, x - 9):x + 10]]) for x, y in np.asarray(X).astype(int) if not large[y, x]])
    p, q = g(marks), g(P); lim = np.median(q) + 2 * regions.mad(q); return 100 * float((p > lim).mean()), 100 * float((q > lim).mean())


def main():
    F = files() + sys.argv[1:]; L = np.load(OUT + '/seg_labels.npz') if os.path.exists(OUT + '/seg_labels.npz') else None; R = []; second = []; med = lambda v: float(np.median(v)) if len(v) else float('nan'); pool = []
    say('map  size    by eye | found missed invented (on a doubtful mark) | by chance | threshold: found invented | mixture: found invented | whole map: discs, found again in the backward scan | area %: flat discs fibres | smallest contrast seen')
    for i, f in enumerate(F):
        m = AnyMap(f); b = AnyMap(f, 1); cal, _, _ = report.calibration(m, []); A, B = report.extract(f, 0, cal), report.extract(f, 1, cal); S = regions.split(A['slope'], A['adh0'], B['slope']); a = objects.find(A['slope'], S['threshold'], m.topo); bb = objects.find(B['slope'], S['threshold'], b.topo)
        c = count(a['discs'], i); ch = np.mean([count(a['discs'], i, d)[1] for d in (BY_EYE['maps'][str(i)]['tile'] // 4 * q for q in (1, 2, 3))]); t = count(pieces(S['stiff']), i); k = count(pieces(L['k2_%d' % i] > 0), i) if L is not None and i < 7 else None
        again = float(np.mean([any(np.hypot(p['x'] - q['x'], p['y'] - q['y']) <= max(8, q['radius']) for q in bb['discs']) for p in a['discs']])) if a['discs'] else float('nan'); kd = a['kind']; nm = m.size_um * 1e3 / m.nx; adh = A['adh0'] * m.k; s = regions.fill(A['slope'])
        h = ndi.gaussian_filter(m.topo - np.median(m.topo, 1, keepdims=True), 1); h = h - objects.local_level(h, kd > 0); fib = kd == 3; mv = np.roll(fib, 60, 1) & (kd == 0); sp = regions.mad(h[kd == 0])
        r = dict(map=i, name=m.name, size_um=m.size_um, use='PS-LDPE, tuning' if i in BY_EYE['tuning'] else 'PS-LDPE, test' if i < 7 else 'SBS-PS, test', by_eye=c[0], found=c[1], missed=c[0] - c[1], invented=c[2], on_doubtful=c[3], by_chance=float(ch), threshold=dict(found=t[1], invented=t[2]), mixture=None if k is None else dict(found=k[1], invented=k[2]), discs=len(a['discs']), again_backward=again,
                 area={n: float((kd == q).mean()) for q, n in enumerate(objects.NAMES)}, cut=a['contrast_cut'], slope={n: med(s[kd == q]) for q, n in enumerate(objects.NAMES)}, adhesion_nN={n: med(adh[kd == q]) for q, n in enumerate(objects.NAMES)}, fibre_height_nm=[med(h[fib]), med(h[mv])])
        if str(i) in SECOND['maps']:          # the second reading of one window: how far do two readings agree, and what does the program find of each
            w1, w2 = BY_EYE['maps'][str(i)]['windows'][0], SECOND['maps'][str(i)]['windows'][0]; assert (w1['y'], w1['x']) == (w2['y'], w2['x']); both = len(match([dict(x=x, y=y, radius=0) for x, y in w2['clear']], w1['clear'])[1])
            second.append('second reading, map %d, window at (%d, %d): first %d discs, second %d, both %d; the program finds %d of the first, %d of the second' % (i, w1['x'], w1['y'], len(w1['clear']), len(w2['clear']), both, len(match(a['discs'], w1['clear'])[1]), len(match(a['discs'], w2['clear'])[1]))); r['second_reading'] = dict(first=len(w1['clear']), second=len(w2['clear']), both=both)
        if i >= 7:          # are the marked spots of the SBS-PS maps real? stiffer in both scans, raised in the height map
            large = ndi.binary_dilation(kd == 1, iterations=3); C = [q for w in BY_EYE['maps'][str(i)]['windows'] for q in w['clear']]; rng = np.random.default_rng(0)
            v = [stand_out(x, C, large, rng) for x in (s, regions.fill(B['slope']), m.topo - np.median(m.topo, 1, keepdims=True))]; r['marks_stand_out'] = v
            second.append('map %d: marked spots (random places) that stand out, %%: slope forward %.0f (%.0f), slope backward %.0f (%.0f), height %.0f (%.0f)' % (i, *v[0], *v[1], *v[2]))
        R.append(r); pool += [(i, 2 * d['radius'] * nm, d['slope'], med(adh[a['label'] == j + 1])) for j, d in enumerate(a['discs'])]
        np.savez_compressed(OUT + '/regions_%d.npz' % i, slope=A['slope'].astype(np.float32), kind=kd, label=a['label'], stiff=S['stiff'], mixture=L['k2_%d' % i] if k is not None else 0, um=m.size_um, name=m.name, topo=m.topo)
        say('%d %-16s %3d | %3d %3d %3d (%d) | %.1f | %3d %3d | %s | %3d, %.0f %% | %.1f %.1f %.1f | %.2f' % (i, '%g um %s' % (m.size_um, r['use'][7:]), c[0], c[1], c[0] - c[1], c[2], c[3], ch, t[1], t[2], '  -   -' if k is None else '%3d %3d' % (k[1], k[2]), r['discs'], 100 * again, *(100 * r['area'][n] for n in objects.NAMES[1:]), r['cut']))
    for s_ in second: say(s_)
    for u in sorted({r['use'] for r in R}): g = [r for r in R if r['use'] == u]; q = lambda h: sum(h(r) for r in g); say('%-16s by eye %d, found %d (%.0f %%), invented %d; threshold found %d, invented %d%s' % (u, q(lambda r: r['by_eye']), q(lambda r: r['found']), 100 * q(lambda r: r['found']) / q(lambda r: r['by_eye']), q(lambda r: r['invented']), q(lambda r: r['threshold']['found']), q(lambda r: r['threshold']['invented']), '' if g[0]['mixture'] is None else ', mixture found %d, invented %d' % (q(lambda r: r['mixture']['found']), q(lambda r: r['mixture']['invented']))))
    say('\nslope / adhesion (nN) of the regions: matrix | flat | discs | fibres; height of the fibres above the matrix beside them, and of matrix 60 pixels away (nm)')
    for r in R: say('%d ' % r['map'] + ' | '.join('%.2f / %.1f' % (r['slope'][n], r['adhesion_nN'][n]) for n in objects.NAMES) + ' ; %.1f, %.1f' % tuple(r['fibre_height_nm']))
    say('\nslope of the discs by diameter (nm): number, median slope, median adhesion'); p = np.array(pool); size = []
    for i in range(len(F)):
        for lo, hi in ((0, 150), (150, 250), (250, 400), (400, 700), (700, 5000)):
            g = p[(p[:, 0] == i) & (p[:, 1] >= lo) & (p[:, 1] < hi)]
            if len(g) >= 3: size.append(dict(map=i, diameter_nm=[lo, hi], n=len(g), slope=med(g[:, 2]), adhesion_nN=med(g[:, 3]))); say('%d  %4d-%4d  %3d  %.2f  %.1f' % (i, lo, hi, len(g), size[-1]['slope'], size[-1]['adhesion_nN']))
    open(HERE + '/results/disc_count.json', 'w').write(json.dumps(dict(maps=R, by_size=size), indent=1).replace('NaN', 'null')); open(HERE + '/results/disc_count.txt', 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__': main()
