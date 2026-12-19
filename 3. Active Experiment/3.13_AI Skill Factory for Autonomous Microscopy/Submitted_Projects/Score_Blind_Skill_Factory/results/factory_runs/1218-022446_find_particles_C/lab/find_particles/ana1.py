import json, math, numpy as np
from collections import Counter
d = json.load(open('<repo>/results/factory_runs/1218-022446_find_particles_C/lab/find_particles/exp1_seed162.json'))
print(d['off'], d['centre'], d['centre0'])
T = d['truth']
cx, cy = d['centre']
def asp(p):
    return p['size_nm']['L'] / p['size_nm']['d'] if 'L' in p['size_nm'] else 1.0
print(Counter(p['population'] for p in T))
wanted = [p for p in T if 10 <= p['equivalent_diameter_nm'] <= 30 and asp(p) >= 3]
print(len(wanted), Counter(p['population'] for p in wanted))
for pop in set(p['population'] for p in T):
    q = [p for p in T if p['population'] == pop]
    print(pop, 'D', np.percentile([p['equivalent_diameter_nm'] for p in q], [0, 25, 50, 75, 100]).round(1),
          'asp', np.percentile([asp(p) for p in q], [0, 50, 100]).round(1))
res = []
for c in d['cand']:
    gx, gy = c[0] + cx, c[1] + cy
    bd, best = 1e9, None
    for p in T:
        dd = math.hypot(p['x_nm'] - gx, p['y_nm'] - gy)
        if dd < bd:
            bd, best = dd, p
    if bd <= 0.5 * best['equivalent_diameter_nm'] + 5:
        res.append((best['population'], best['equivalent_diameter_nm'], asp(best), c[2], c[3], c[4]))
print(len(res), 'matched any of', len(d['cand']))
print(Counter(r[0] for r in res))
for pop in set(r[0] for r in res):
    R = np.array([r[1:5] for r in res if r[0] == pop])
    print(pop, len(R), 'trueD %.1f trueA %.1f measD %.1f measA %.1f' % tuple(np.median(R, 0)))
rods = [r for r in res if r[1] <= 30 and r[2] >= 3]
print('wanted matched', len(rods), 'of which passed', sum(r[5] for r in rods))
for r in rods[:40]:
    print(r[0], round(r[1], 1), round(r[2], 1), r[3], r[4], r[5])
# for passing candidates: what class do they match
ps = [r for r in res if r[5]]
print('passing matched', len(ps), Counter(r[0] for r in ps), 'passing total', sum(c[4] for c in d['cand']))
