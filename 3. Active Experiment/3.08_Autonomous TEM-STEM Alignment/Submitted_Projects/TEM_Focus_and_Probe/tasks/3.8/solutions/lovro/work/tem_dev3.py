import sys, time, numpy as np
sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
from tem_lib import *
m = tk.connect()
series = [(-150, -125, -100, -75, -50, -25), (-110, -95, -80, -65, -50, -35), (-200, -160, -120, -80, -40, -10, 20, 50)]
for seed in (101, 103, 105, 106):
    m.set(kV=200); info = m.challenge("tem-focus-stig", seed=seed)
    mis = m.reveal()["hidden"]["mis"]; tgt = info["target"]["df_true_nm"]; Cs = cs_from_scherzer(tgt)
    m.aberrations(A1=(0, 0))
    for ser in series:
        knobs = [t - mis["df"] for t in ser]
        imgs = []
        for k in knobs:
            m.set(defocus_nm=k); imgs.append(np.asarray(m.acquire().image, float))
        init = (mis["df"] + 3, mis["A1"][0] + 2, mis["A1"][1] - 2)
        t = time.time(); x, c = fit_series_general(imgs, knobs, Cs, init)
        print(seed, ser[0], ser[-1], len(ser), f"{time.time()-t:.1f}s", "general err", round(x[0] - mis["df"], 3), np.round(x[1:3] - mis["A1"], 3), f"{c:.4f}", flush=True)
    m.end_challenge()
