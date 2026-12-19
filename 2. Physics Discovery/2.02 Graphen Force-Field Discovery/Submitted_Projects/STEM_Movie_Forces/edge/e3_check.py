"""Checks for e3_edge.py: (1) same comparison split by C coordination (1 or 2 neighbours);
(2) detection blinks: absent at f+1 but back at f+2 - if bright Si hides its neighbours, blinks rise next to Si too."""
import json, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import fisher_exact
L = np.load('coords_corrected.npy', allow_pickle=True)[()]; ks = sorted(L); a = json.load(open('scale.json'))['cc_px']; K = 5
def shift(p0, p1):
    d, j = cKDTree(p1).query(p0); m = d < 0.3 * a; return np.median(p1[j[m]] - p0[m], 0)
rows = []
for f in range(len(ks) - K):
    A = L[ks[f]]; p = A[:, :2]; c = A[:, 2].astype(int); t = cKDTree(p)
    deg = np.array([sum(1 for j in l if j != i and np.linalg.norm(p[j] - p[i]) > 0.7 * a) for i, l in enumerate(t.query_ball_point(p, 1.3 * a))])
    si = np.nonzero(c == 1)[0]; dsi = cKDTree(p[si]).query(p)[0] / a if len(si) else np.full(len(p), 99.)
    miss = []
    for g in range(f + 1, f + 1 + K):
        Pn = L[ks[g]][:, :2]; miss.append(cKDTree(Pn).query(p + shift(p, Pn))[0] > 0.4 * a)
    miss = np.array(miss); lost = miss.all(0); blink = miss[0] & ~miss[1]
    inside = (p[:, 0] > 2 * a) & (p[:, 0] < 512 - 2 * a) & (p[:, 1] > 2 * a) & (p[:, 1] < 512 - 2 * a)
    for i in np.nonzero((c == 0) & inside)[0]: rows.append((deg[i], dsi[i], lost[i], blink[i]))
R = np.array(rows, float); near = R[:, 1] < 1.3; far = R[:, 1] > 3
def cmp(m, col):
    a1, n1 = int(R[m & near, col].sum()), int((m & near).sum()); a2, n2 = int(R[m & far, col].sum()), int((m & far).sum())
    return dict(near=f'{a1}/{n1} = {a1 / max(n1, 1):.3f}', far=f'{a2}/{n2} = {a2 / max(n2, 1):.3f}', ratio=round((a1 / max(n1, 1)) / max(a2 / max(n2, 1), 1e-9), 2),
                p=float(fisher_exact([[a1, n1 - a1], [a2, n2 - a2]])[1]))
out = {'lost, edge C with 1 neighbour': cmp(R[:, 0] == 1, 2), 'lost, edge C with 2 neighbours': cmp(R[:, 0] == 2, 2),
       'blink, edge C': cmp(R[:, 0] < 3, 3), 'blink, interior C': cmp(R[:, 0] == 3, 3)}
print(json.dumps(out, indent=1)); json.dump(out, open('e3_check.json', 'w'), indent=1)
