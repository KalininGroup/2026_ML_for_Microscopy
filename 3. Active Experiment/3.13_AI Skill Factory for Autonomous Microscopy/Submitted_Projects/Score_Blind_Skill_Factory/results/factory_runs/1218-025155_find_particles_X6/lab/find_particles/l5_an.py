import sys, math, pickle, collections
import numpy as np
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
d = pickle.load(open(LAB + 'l5_blob_%s.pkl' % sys.argv[1], 'rb'))
ps, dbg, par, tr = d['ps'], d['dbg'], d['params'], d['truth']
ox, oy = tr['offset_nm']; cx, cy = tr['centre_nm']
def asp(p):
    s = p['size_nm']; return s['L'] / max(s.get('d', 1.0), 1e-6) if 'L' in s else 1.0
def wanted(p):
    return par['size_nm'][0] <= p['equivalent_diameter_nm'] <= par['size_nm'][1] and par['aspect'][0] <= asp(p) <= par['aspect'][1]
P = np.array([[p['x_nm'] - ox, p['y_nm'] - oy] for p in ps])
B = np.array([[cx + f['x'], cy + f['y']] for f in dbg])
print('n truth', len(ps), 'n blobs', len(B), 'wanted', sum(wanted(p) for p in ps))
# nearest truth for every blob
from scipy.spatial import cKDTree
t = cKDTree(P)
dist, idx = t.query(B)
print('blob->nearest truth distance pct 25/50/75/90', np.percentile(dist, [25, 50, 75, 90]).round(1))
rows = collections.defaultdict(list)
for f, di, ii in zip(dbg, dist, idx):
    p = ps[ii]
    tol = 0.5 * p['equivalent_diameter_nm'] + 5
    pop = p['population'] if di <= tol else 'none'
    rows[pop].append((f['deq'], f['asp'], p['equivalent_diameter_nm'] if di <= tol else np.nan, wanted(p) if di <= tol else False))
for pop, v in rows.items():
    v = np.array(v, dtype=float)
    print(pop, len(v), 'meas deq pct 10/50/90', np.percentile(v[:, 0], [10, 50, 90]).round(1), 'meas asp pct 10/50/90', np.percentile(v[:, 1], [10, 50, 90]).round(2),
          'true deq med', np.nanmedian(v[:, 2]).round(1) if pop != 'none' else '-', 'wanted frac', v[:, 3].mean().round(2))
# recall ceiling: wanted particles with a blob within tolerance
Bt = cKDTree(B)
for pop in ('MgO cube', 'Au sphere', 'ZnO rod'):
    sel = [p for p in ps if p['population'] == pop and wanted(p)]
    if not sel: continue
    hit = sum(1 for p in sel if Bt.query([p['x_nm'] - ox, p['y_nm'] - oy])[0] <= 0.5 * p['equivalent_diameter_nm'] + 5)
    print('wanted', pop, len(sel), 'with a blob', hit)
allw = [p for p in ps if wanted(p)]
# measured vs true size for blobs on wanted-size particles, by population
for pop in ('MgO cube', 'Au sphere', 'ZnO rod'):
    xs = []
    for f, di, ii in zip(dbg, dist, idx):
        p = ps[ii]
        if p['population'] == pop and di <= 0.5 * p['equivalent_diameter_nm'] + 5:
            xs.append((p['equivalent_diameter_nm'], f['deq'], f['asp']))
    xs = np.array(xs)
    if len(xs) < 5: continue
    print(pop, 'n', len(xs), 'corr(true,meas) %.2f' % np.corrcoef(xs[:, 0], xs[:, 1])[0, 1], 'median meas/true %.2f' % np.median(xs[:, 1] / xs[:, 0]))
    for lo, hi in ((0, 10), (10, 16), (16, 22), (22, 30), (30, 40), (40, 60), (60, 200)):
        s = xs[(xs[:, 0] >= lo) & (xs[:, 0] < hi)]
        if len(s): print('   true', lo, hi, 'n', len(s), 'meas deq med %.1f p10 %.1f p90 %.1f' % (np.median(s[:, 1]), np.percentile(s[:, 1], 10), np.percentile(s[:, 1], 90)), 'asp med %.2f' % np.median(s[:, 2]))
# in the returned set: which populations / sizes
pos = np.array(d['positions'])
dr, ir = t.query(pos - np.array([ox, oy]) if False else pos)
c = collections.Counter()
for di, ii in zip(dr, ir):
    p = ps[ii]
    c[(p['population'] if di <= 0.5 * p['equivalent_diameter_nm'] + 5 else 'none', bool(wanted(p)) if di <= 0.5 * p['equivalent_diameter_nm'] + 5 else False)] += 1
print('returned composition', dict(c))
