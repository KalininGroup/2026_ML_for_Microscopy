import sys, numpy as np
sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
from tem_lib import *
m = tk.connect()
series = [(-140, -110, -80, -50), (-120, -100, -80, -60), (-200, -150, -100, -50), (-90, -75, -60, -45)]
for seed in (101, 103, 105, 107):
    m.set(kV=200); info = m.challenge("tem-focus-stig", seed=seed)
    mis = m.reveal()["hidden"]["mis"]; tgt = info["target"]["df_true_nm"]; Cs = cs_from_scherzer(tgt)
    m.aberrations(A1=(0, 0))
    for ser in series:
        knobs = [t - mis["df"] for t in ser]
        imgs = []
        for k in knobs:
            m.set(defocus_nm=k); imgs.append(np.asarray(m.acquire().image, float))
        init = (mis["df"] + 3, mis["A1"][0] + 2, mis["A1"][1] - 2)
        x3, c3 = fit_series(imgs, knobs, Cs, init)
        x4, c4 = fit_series(imgs, knobs, Cs, init + (0.0,))
        print(seed, ser, "no-psi err", round(x3[0] - mis["df"], 3), np.round(x3[1:3] - mis["A1"], 3), f"{c3:.4f}",
              "| psi err", round(x4[0] - mis["df"], 3), np.round(x4[1:3] - mis["A1"], 3), "psi", round(x4[3], 3), f"{c4:.4f}")
    m.end_challenge()
