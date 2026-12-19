"""Per-attempt success rate of the zero-start continuation on random synthetic aberrations (numpy-model images). python success_rate.py N SEEDBASE [topk]"""
import sys, time
import numpy as np, torch
import cont as C, tmodel as M
from basin import TOL

n, base = int(sys.argv[1]), int(sys.argv[2]); topk = int(sys.argv[3]) if len(sys.argv) > 3 else 3
cm = C.model_for(45, 512)
ok = 0
for i in range(n):
    rng = np.random.default_rng(base + i)
    ang = lambda: rng.uniform(0, 2 * np.pi)
    x = torch.zeros(10, dtype=torch.float64)
    x[0] = rng.uniform(-37, 37); x[1] = rng.uniform(-60, 60)
    for idx, mag in ((2, rng.uniform(15, 115)), (4, rng.uniform(200, 2500)), (6, rng.uniform(130, 2100)), (8, rng.uniform(0.4, 14))):
        a = ang(); x[idx], x[idx + 1] = mag * np.cos(a), mag * np.sin(a)
    obs = cm.forward(x)[0].numpy()
    t = time.time()
    xs, l = C.solve(obs, C.grid_starts(), verbose=False, topk=topk)
    good = l < 1.0
    ok += good
    print(f"sample {i}: success {int(good)} loss {l:9.2f} time {time.time()-t:4.0f}s |B2| {float(torch.hypot(x[6], x[7])):6.0f} |A2| {float(torch.hypot(x[4], x[5])):6.0f} |A1| {float(torch.hypot(x[2], x[3])):5.0f} C1 {float(x[0]):5.1f} C3 {float(x[1]):5.1f}", flush=True)
print(f"success {ok}/{n}")
