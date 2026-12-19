import re, collections, numpy as np
t = open('<home>/.claude/projects/<project>/3e46e460-3042-43d4-a9e8-dec7367b635a/tool-results/b3zp9pf96.txt').read().split('\n')
seed = None; R = collections.defaultdict(list)
for l in t:
    if l.startswith('seed'): seed = l.split()[1]
    m = re.match(r'eqd ([\d.]+) asp ([\d.]+) dA ([\d.]+) L ([\d.]+) W ([\d.]+) dark ([\d.-]+) -> (\S+)', l)
    if m:
        # columns: eqd, asp, de, dA, L, W
        v = [float(x) for x in m.groups()[:6]]; tag = m.group(7)
        k = tag.split('/')[0]
        tr = [float(tag.split('/')[1]), float(tag.split('/')[2])] if k != 'none' else [0, 0]
        R[(seed, k)].append(v + tr)
for k, v in sorted(R.items()):
    a = np.array(v); print(k, len(v))
    if k[1] != 'none':
        print('  true eqd med %.1f; est/true eqd med %.2f p10 %.2f p90 %.2f' % (np.median(a[:, 7-1+0+0] if False else a[:, 6]), np.median(a[:, 0] / np.maximum(a[:, 6], 1)), *np.percentile(a[:, 0] / np.maximum(a[:, 6], 1), [10, 90])))
        print('  true asp med %.1f; est asp p10/50/90' % np.median(a[:, 7]), np.percentile(a[:, 1], [10, 50, 90]), ' L/W moment', np.percentile(a[:, 4] / np.maximum(a[:, 5], 1e-6), [10, 50, 90]))
        print('  dA med %.1f L med %.1f W med %.1f' % (np.median(a[:, 3]), np.median(a[:, 4]), np.median(a[:, 5])))
    else:
        print('  est eqd p10/50/90', np.percentile(a[:, 0], [10, 50, 90]), 'asp', np.percentile(a[:, 1], [10, 50, 90]))
        print('  dA med %.1f L med %.1f W med %.1f' % (np.median(a[:, 3]), np.median(a[:, 4]), np.median(a[:, 5])))
