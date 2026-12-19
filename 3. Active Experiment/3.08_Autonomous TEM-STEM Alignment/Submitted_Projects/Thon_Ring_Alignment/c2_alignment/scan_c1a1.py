"""Does a dense (C1, A1x, A1y) scan at small aperture locate the truth when B2/A2 are zero (our assumption)?  python scan_c1a1.py th SEED"""
import sys, time
import numpy as np, torch
import cont as C, fit_poc as F, tmodel as M
from basin import TOL
import temview_kit as tk

th, seed = float(sys.argv[1]), int(sys.argv[2])
Nc = 128 if th <= 3 else 160 if th <= 4 else 192
m = tk.connect(); m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)
obs_t = torch.tensor(np.asarray(m.acquire().arrays['pattern']), dtype=torch.float64)
cm = C.model_for(th, Nc); o = obs_t[cm.ys, cm.xs]
c1 = np.arange(-40, 41, 5.0); a1 = np.arange(-130, 131, 13.0)
G = np.array([(a, b, c) for a in c1 for b in a1 for c in a1])
for label, base in (("B2=A2=0", torch.zeros(10, dtype=torch.float64)), ("B2,A2 at truth", tv * torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 0, 0.]))):
    t = time.time(); L = []
    for i in range(0, len(G), 64):
        x = base.repeat(len(G[i:i + 64]), 1)
        x[:, 0] = torch.tensor(G[i:i + 64, 0]); x[:, 2] = torch.tensor(G[i:i + 64, 1]); x[:, 3] = torch.tensor(G[i:i + 64, 2])
        L.append(((cm.forward_pts(x) - o) ** 2).sum(1))
    L = torch.cat(L).numpy(); o_i = np.argsort(L)
    tgt = tv[[0, 2, 3]].numpy()
    print(f"{label}: {time.time()-t:.0f}s  truth(C1,A1x,A1y)={tgt.round(0)}  loss median {np.median(L):.0f}")
    for j in o_i[:6]:
        print("   ", G[j], "loss", round(L[j], 1))
    d = np.abs(G - tgt).max(1); jb = np.argmin(d); print("    nearest grid pt", G[jb], "loss", round(L[jb], 1), "rank", int(np.where(o_i == jb)[0][0]))
