"""Success of the continuation vs initial B2 error (others zero).  python b2_funnel.py SEED"""
import sys
import numpy as np, torch
import cont as C, fit_poc as F
from basin import TOL
import temview_kit as tk

seed = int(sys.argv[1]); m = tk.connect(); m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)
obs_t = torch.tensor(np.asarray(m.acquire().arrays['pattern']), dtype=torch.float64)
print("truth B2 (nm)", tv[6:8].numpy().round(0))
for r in (100, 200, 300, 450, 600, 900):
    ok = []
    for k in range(6):
        a = 2 * np.pi * k / 6
        x = torch.zeros(10, dtype=torch.float64)
        x[6:8] = tv[6:8] + torch.tensor([r * np.cos(a), r * np.sin(a)])
        for th, act, Nc in C.STAGES:
            x, l = C.run_stage(obs_t, x, th, act, Nc)
        ok.append(int(l < 1.0))
    print(f"B2 start error radius {r:4d} nm: success {ok}", flush=True)
