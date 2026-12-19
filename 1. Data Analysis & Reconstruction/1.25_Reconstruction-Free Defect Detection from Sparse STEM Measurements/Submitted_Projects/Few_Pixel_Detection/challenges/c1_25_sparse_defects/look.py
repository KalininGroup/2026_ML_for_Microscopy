import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from crystal import *
f, ax = plt.subplots(2, 5, figsize=(22, 9))
yy, xx = np.mgrid[:N, :N]; p = np.stack([yy.ravel(), xx.ravel()], 1)
for row, i in zip(ax, (1, 40)):
    I, d = load(i); G = lattice(p, I.ravel()); A = np.linalg.inv(G).T; print(i, "a, b lengths", np.linalg.norm(A, axis=1), "angle", np.degrees(np.arccos(A[0] @ A[1] / np.prod(np.linalg.norm(A, axis=1)))))
    ph = (p @ G.T) % 1; H = 24; h = lambda w, q: np.histogramdd(q, bins=(H, H), range=((0, 1), (0, 1)), weights=w)[0]
    # local phase: does the lattice bend?
    for g in G:
        z = (I - I.mean()) * np.exp(-2j * np.pi * (yy * g[0] + xx * g[1])); b = z.reshape(8, 128, 8, 128).mean((1, 3)); t = np.angle(b / b.mean()) / 2 / np.pi; print("phase drift (cells) min max", t.min().round(3), t.max().round(3))
    cell = h(I.ravel(), ph) / h(np.ones(N * N), ph); row[0].imshow(cell); row[0].set_title("mean cell")
    q = (d @ G.T) % 1; row[1].plot(q[:, 1] * H, q[:, 0] * H, "r."); row[1].imshow(cell); print("defect phase spread", np.abs(np.exp(2j * np.pi * q).mean(0)).round(3), "mean", (np.angle(np.exp(2j * np.pi * q).mean(0)) / 2 / np.pi % 1).round(3))
    c = d.round().astype(int); c = c[((c > 20) & (c < N - 21)).all(1)]; s = np.stack([I[a-20:a+21, b-20:b+21] for a, b in c]).mean(0)
    n = np.round(d @ G.T - q.mean(0) * 0 - 0) ; o = ((np.angle(np.exp(2j * np.pi * q).mean(0)) / 2 / np.pi) % 1)
    S = np.array([(a, b) for a in range(-150, 150) for b in range(-150, 150)]) + o; S = S @ A; S = S[((S > 21) & (S < N - 22)).all(1)]; far = np.array([np.hypot(*(d - x).T).min() > 5 for x in S])
    r = S[far].round().astype(int); t = np.stack([I[a-20:a+21, b-20:b+21] for a, b in r]).mean(0); row[2].imshow(s); row[2].set_title("mean at defects %d" % len(c)); row[3].imshow(t, vmin=s.min(), vmax=s.max()); row[3].set_title("same site, no defect %d" % len(r)); row[4].imshow(s - t); row[4].set_title("difference"); print("diff min max", (s - t).min(), (s - t).max())
    m = lambda X: np.array([I[a-3:a+4, b-3:b+4].mean() for a, b in X]); u, w = m(c), m(r); print("site brightness defect %.1f +- %.1f other %.1f +- %.1f" % (u.mean(), u.std(), w.mean(), w.std()), "lowest others", np.sort(w)[:8].round(1))
plt.tight_layout(); plt.savefig("/tmp/mic_look.png", dpi=50)
