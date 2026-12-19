"""Front motion along vs across the lamellae at matched local shape, with block bootstrap and shifted-topography control."""

import re
from pathlib import Path

src = Path(__file__).with_name("spatial_features.py").read_text().split("# --- model comparison")[0]
exec(src)
G = np.r_[Gt, Ge]
P = np.r_[Pt, Pe]
y = np.r_[yt, ye]
b = np.r_[build(tr, tp)[3], be]
e = G[:, 0] <= 2
a = P[:, 3]
q = np.quantile(G[e, 2], np.linspace(0, 1, 7))
q[-1] += 1


def mh(y, G, a, b=None):
    num = den = 0
    rows = []
    for k in range(6):
        m = (G[:, 2] >= q[k]) & (G[:, 2] < q[k + 1])
        l = m & (a < -0.4)
        c = m & (a > 0.4)
        if l.sum() < 20 or c.sum() < 20:
            continue
        w = l.sum() * c.sum() / (l.sum() + c.sum())
        num += w * y[l].mean()
        den += w * y[c].mean()
        rows.append((round(q[k], 2), round(y[l].mean(), 3), round(y[c].mean(), 3), int(l.sum()), int(c.sum())))
    return num / den, rows


r, rows = mh(y[e], G[e], a[e])
print("curvature-matched ratio %.2f" % r)
[print("  local old fraction>=", *x) for x in rows]
bb = b[e]
ub = np.unique(bb)
ix = {u: np.where(bb == u)[0] for u in ub}
rng = np.random.default_rng(1)
o = []
ye_, Ge_, ae_ = y[e], G[e], a[e]
for _ in range(300):
    j = np.concatenate([ix[u] for u in rng.choice(ub, len(ub))])
    o.append(mh(ye_[j], Ge_[j], ae_[j])[0])
print("block-bootstrap CI", np.percentile(o, [2.5, 97.5]).round(2), "blocks", len(ub))
nl = []
for k in range(60):
    tq = topo(np.roll(H, rng.integers(40, 198, 2), (0, 1)))
    aa = np.r_[build(tr, tq)[1], build(te, tq)[1]][:, 3]
    nl.append(mh(ye_, Ge_, aa[e])[0])
print("shifted null matched", np.percentile(nl, [2.5, 50, 97.5]).round(2), "max", np.max(nl).round(2))
# front speed, nm/min: area lost / perimeter
for i0, i1 in ((0, 10), (10, 20), (20, 37)):
    v = [
        (S[i] & ~S[i + 1]).sum() / max(((edt(S[i]) == 1)).sum(), 1) * 10000 / 256 / (t[i + 1] - t[i])
        for i in range(i0, i1)
    ]
    print("mean front speed frames", i0, i1, "%.2f nm/min" % np.mean(v))
