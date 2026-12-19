"""Offline: success of the solver on (truth of SEED) + random known offsets, as used by the retry loop. python seed5_retry.py SEED N scale"""
import sys, time
import numpy as np, torch
import cont as C, fit_poc as F
import temview_kit as tk

seed, n, scale = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
m = tk.connect(); m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)
cm = C.model_for(45, 512)
rng = np.random.default_rng(7)
ok = 0
for i in range(n):
    d = torch.tensor([rng.uniform(-30, 30), rng.uniform(-30, 30), *rng.uniform(-70, 70, 2), *rng.uniform(-1200, 1200, 2), *rng.uniform(-1000, 1000, 2), *rng.uniform(-3, 3, 2)])
    # order of d matches submission: [C1, C3, A1xy, A2xy, B2xy, A3xy] -> same layout as x
    x = tv + scale * d
    obs = cm.forward(x)[0].numpy()
    t = time.time()
    xs, l = C.solve(obs, C.grid_starts(), verbose=False, topk=3)
    ok += l < 1
    print(f"trial {i}: success {int(l<1)} loss {l:9.1f} {time.time()-t:3.0f}s total |B2| {float(torch.hypot(x[6],x[7])):5.0f} |A2| {float(torch.hypot(x[4],x[5])):5.0f} |A1| {float(torch.hypot(x[2],x[3])):4.0f} C1 {float(x[0]):5.1f} C3 {float(x[1]):5.1f} |A3| {float(torch.hypot(x[8],x[9])):4.1f}", flush=True)
print("success", ok, "/", n)
