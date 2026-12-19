import sys, time, numpy as np
sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
from tem_lib import *
m = tk.connect()
for seed in range(101, 106):
    m.set(kV=200); info = m.challenge("tem-focus-stig", seed=seed)
    mis = m.reveal()["hidden"]["mis"]; tgt = info["target"]["df_true_nm"]; Cs = cs_from_scherzer(tgt)
    r = m.analyze("fit_ctf")["result"]
    off0 = r["defocus_nm"] - 0  # knob 0
    a = np.radians(r["astigmatism_deg"]); a1 = (r["astigmatism_nm"] * np.cos(2 * a), r["astigmatism_nm"] * np.sin(2 * a))
    # series around target in true defocus
    knobs = [t - off0 for t in (-140, -110, -80, -50)]
    imgs = []
    for k in knobs:
        m.set(defocus_nm=k); imgs.append(np.asarray(m.acquire().image, float))
    t = time.time()
    (off, ax, ay), c = fit_series(imgs, knobs, Cs, (off0, a1[0], a1[1]))
    print(seed, f"t={time.time()-t:.1f}s", "fit_ctf err", round(off0 - mis['df'], 2), np.round(np.array(a1) - mis['A1'], 2),
          "| joint err", round(off - mis["df"], 3), np.round(np.array([ax, ay]) - mis["A1"], 3), "cost", round(c, 4))
    m.end_challenge()
