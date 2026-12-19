import sys
sys.path.insert(0, 'external/repo')
from mlm3 import skills
import numpy as np, collections

ps = skills._particles('MgO_Au_ZnO_powder', -6000, -6000, 6000, 6000)
print(len(ps))
by = collections.defaultdict(list)
for p in ps:
    by[p['population']].append(p)
for k, v in by.items():
    d = np.array([float(p['equivalent_diameter_nm']) for p in v])
    print(k, len(v), 'deq pct 5/25/50/75/95', np.percentile(d, [5, 25, 50, 75, 95]).round(1), v[0]['size_nm'])
    if v[0]['shape'] == 'rod':
        a = np.array([p['size_nm']['L'] / p['size_nm']['d'] for p in v])
        print('  aspect', np.percentile(a, [0, 50, 100]).round(1))
for lo in (10, 20, 40):
    hi = 3 * lo
    for asp in ([1, 1.6], [3, 50]):
        n = 0
        c = collections.Counter()
        for p in ps:
            a = p['size_nm']['L'] / p['size_nm']['d'] if 'L' in p['size_nm'] else 1.0
            if lo <= p['equivalent_diameter_nm'] <= hi and asp[0] <= a <= asp[1]:
                n += 1
                c[p['population']] += 1
        print('req', lo, hi, asp, 'wanted', n, 'of', len(ps), dict(c))
