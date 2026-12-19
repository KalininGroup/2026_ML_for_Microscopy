import re, collections, numpy as np
t = open('<home>/.claude/projects/<project>/3e46e460-3042-43d4-a9e8-dec7367b635a/tool-results/b3zp9pf96.txt').read().split('\n')
rows = []
for l in t:
    m = re.match(r'eqd ([\d.]+) asp ([\d.]+) dA ([\d.]+) L ([\d.]+) W ([\d.]+) dark ([\d.-]+) -> (\S+)', l)
    if m:
        v = [float(x) for x in m.groups()[:6]]; tag = m.group(7); k = tag.split('/')[0]
        rows.append((k, v))
for th in (1.4, 1.6, 1.8, 2.0, 2.2, 2.5):
    c = collections.Counter(); tot = collections.Counter()
    for k, v in rows:
        r = v[4] / max(v[5], 1e-6)
        tot[k] += 1
        if r > th: c[k] += 1
    print(th, {k: "%d/%d" % (c[k], tot[k]) for k in tot})
# ZnO and MgO sorted by fill: use dA^2 vs L*W : rectangularity proxy
for k in ('ZnO', 'MgO', 'none'):
    a = np.array([v for kk, v in rows if kk == k])
    fill = (np.pi / 4) * a[:, 3] ** 2 / np.maximum(a[:, 4] * a[:, 5] * 1.0, 1e-6)
    print(k, 'fill p10/50/90', np.percentile(fill, [10, 50, 90]))
