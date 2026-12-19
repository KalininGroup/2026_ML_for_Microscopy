"""Data behind demo/index.html: rate-law ensemble and switching order."""

from hybrid_model import *
import base64, io, json
from PIL import Image

S, _ = steps(C)
h = H.mean(0)
tp = topo(h)
p, A = fitlaw(S)
print(
    "full law k=%.2f Va=%.1f m=%.2f" % tuple(np.exp(p)),
    "rmse",
    np.sqrt(np.mean((law(p, A[0], 0, N - 1) - A) ** 2)).round(2),
    "A",
    A[[0, 19, 38]].round(1),
)
# law ensemble: moving-block residual bootstrap refits, full record
res = A - law(p, A[0], 0, N - 1)
rng = np.random.default_rng(0)
L = [p]
for k in range(40):
    e = np.concatenate([res[s : s + 5] for s in rng.integers(0, N - 5, 9)])[:N]
    y = law(p, A[0], 0, N - 1) + e
    y[0] = A[0]
    L.append(least_squares(lambda q: np.r_[law(q, y[0], 0, N - 1) - y, 1e-2 * (q - np.array([-1.0, 0.0, 1.0]))], p).x)
L = np.array(L)
print(
    "Va 95%",
    np.percentile(np.exp(L[:, 1]), [2.5, 97.5]).round(1),
    "m",
    np.percentile(np.exp(L[:, 2]), [2.5, 97.5]).round(1),
)
# switching order: observed time where switched; model rollout beyond for the remainder
M, age = train(S, tp, "GTM", "gbt")
T = np.where(S[0], Tall.astype(float), -1)
s = S[-1].copy()
rest = int((s & B).sum())
K = 12
acc = np.zeros(s.shape)
n = 40
Af = np.linspace(A[-1], 0.3, n + 1)[1:]
P = hroll(M, s, age, Af, np.full(n, 11.5), tp, "GTM", K=K)
rank = np.where(s, N + P.sum(0), T)
m = S[0] & B
tie = edt(S[0]) * 1e-3 + rng.random(m.shape) * 1e-4
o = np.argsort((rank + tie)[m])
r = np.full(m.shape, 65535, int)
v = np.empty(m.sum(), int)
v[o] = np.arange(m.sum())
r[m] = v
print("pixels", m.sum(), "um2", m.sum() * um)
rgb = np.zeros(m.shape + (3,), np.uint8)
lo, hi = np.percentile(h, [2, 98])
rgb[..., 2] = np.clip((h - lo) / (hi - lo), 0, 1) * 255
rgb[..., 0] = r >> 8
rgb[..., 1] = r & 255
b = io.BytesIO()
Image.fromarray(rgb[::-1]).save(b, "PNG")
json.dump(
    dict(
        img=base64.b64encode(b.getvalue()).decode(),
        law=L.round(4).tolist(),
        A=A.round(2).tolist(),
        t=t.round(1).tolist(),
        V=V.tolist(),
        um=um,
        n=int(m.sum()),
    ),
    open("demo.json", "w"),
)
print(len(open("demo.json").read()))
for nm, Vs in (("hold 4", 4), ("hold 8", 8), ("hold 11.5", 11.5)):
    f = []
    for q in L:
        a = A[0]
        for _ in range(2240):
            a = max(a - np.exp(q[0] - np.exp(q[1]) / Vs) * (a / 20) ** np.exp(q[2]) * 0.1, 1e-3)
        f.append(a)
    print(nm, np.percentile(f, [2.5, 50, 97.5]).round(1))
