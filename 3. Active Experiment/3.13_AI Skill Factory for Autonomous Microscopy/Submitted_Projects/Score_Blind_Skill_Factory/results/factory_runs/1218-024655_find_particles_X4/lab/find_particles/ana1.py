import pickle, numpy as np
B = 'results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/'
d = pickle.load(open(B + 'exp1_seed262.pkl', 'rb'))
rows = [r for r in d['rows'] if r['ndet'] > 0]
h = d['res']['halo_nm_on_diameter']; print('h', h)
print('true aspects', np.percentile([r['a'] for r in d['rows']], [0, 10, 50, 90, 100]).round(2))
dd = np.array([r['size']['d'] for r in rows]); LL = np.array([r['size']['L'] for r in rows])
est = np.array([r['est'] for r in rows])  # eqd,a,de,dA,L,W,dark
W = est[:, 5]; L = est[:, 4]; dA = est[:, 3]
print('n', len(rows))
for lo, hi in [(0, 15), (15, 20), (20, 25), (25, 35), (35, 60)]:
    s = (dd >= lo) & (dd < hi)
    if s.sum() < 3:
        continue
    print('d in', lo, hi, 'n', s.sum(), 'W med', np.median(W[s]).round(1), 'W/1.155-h', np.median(W[s] / 1.155 - h).round(1),
          'true d med', np.median(dd[s]).round(1), '| L med', np.median(L[s]).round(1), 'true L med', np.median(LL[s]).round(1),
          'L-h', np.median(L[s] - h).round(1), 'moment asp', np.median(L[s] / W[s]).round(2))
print('W fit', np.polyfit(dd, W, 1).round(2), ' L fit', np.polyfit(LL, L, 1).round(2))
print('est eqd<20', (est[:, 0] < 20).sum(), ' eqd>60', (est[:, 0] > 60).sum(), ' asp<3 (rod branch)',
      ((est[:, 1] < 3) & (est[:, 1] != 1)).sum(), ' compact branch(asp==1)', (est[:, 1] == 1).sum())
print('true D of those with est eqd>60:', np.round(sorted([r['D'] for r, e in zip(rows, est) if e[0] > 60]), 0)[:20])
print('true a of rod-branch asp<3:', np.round(sorted([r['a'] for r, e in zip(rows, est) if e[1] < 3 and e[1] != 1]), 1)[:20])
print('true d of compact-branch:', np.round(sorted([r['size']['d'] for r, e in zip(rows, est) if e[1] == 1]), 0)[:30])
print('moment aspect of compact-branch ones', np.round(sorted([e[4] / e[5] for r, e in zip(rows, est) if e[1] == 1]), 2)[:30])
# seed 16
d = pickle.load(open(B + 'exp1_seed16.pkl', 'rb'))
rows = [r for r in d['rows'] if r['ndet'] > 0]
est = np.array([r['est'] for r in rows]); Dt = np.array([r['D'] for r in rows])
print('seed16 shapes', {s: sum(1 for r in d['rows'] if r['shape'] == s) for s in set(r['shape'] for r in d['rows'])})
for lo, hi in [(40, 50), (50, 60), (60, 80), (80, 120)]:
    s = (Dt >= lo) & (Dt < hi)
    if s.sum() < 2:
        continue
    print('D', lo, hi, 'n', s.sum(), 'est eqd med', np.median(est[s, 0]).round(1), 'q10/q90', np.percentile(est[s, 0], [10, 90]).round(1),
          'in window', ((est[s, 0] >= 40) & (est[s, 0] <= 120)).sum(), 'est aspect==1', (est[s, 1] == 1).sum())
print('est eqd<40:', (est[:, 0] < 40).sum(), ' est asp>1.6:', (est[:, 1] > 1.6).sum())
