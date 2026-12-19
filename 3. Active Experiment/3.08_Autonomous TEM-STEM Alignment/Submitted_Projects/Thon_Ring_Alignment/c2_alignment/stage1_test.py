"""Which first-stage aperture / start grid reaches the right basin? python stage1_test.py th SEED..."""
import sys, time
import numpy as np, torch
import cont as C, fit_poc as F, tmodel as M
from basin import TOL
import temview_kit as tk

th = float(sys.argv[1])
Nc = 128 if th <= 3 else 192
m = tk.connect()
for seed in [int(a) for a in sys.argv[2:]]:
    m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
    tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)
    obs_t = torch.tensor(np.asarray(m.acquire().arrays['pattern']), dtype=torch.float64)
    t = time.time(); res = []
    for s in C.grid_starts():
        x, l = C.run_stage(obs_t, s, th, C.P_LOW, Nc)
        res.append((l, x))
    res.sort(key=lambda r: r[0])
    print(f"seed {seed} th {th}: {time.time()-t:.0f}s; best3 loss", [round(r[0], 2) for r in res[:3]])
    for l, x in res[:2]:
        print("   err/tol", ((x - tv).abs() / TOL).numpy().round(1)[[0, 2, 3, 4, 5, 6, 7]])
    # what does the truth-vicinity give: loss at the truth projected to active params (others zero)
    z = tv.clone(); z[[1, 8, 9]] = 0
    print("   loss at truth w/ C3=A3=0:", round(((C.model_for(th, Nc).forward_pts(z)[0] - obs_t[C.model_for(th, Nc).ys, C.model_for(th, Nc).xs]) ** 2).sum().item(), 2))
    m.end_challenge()
