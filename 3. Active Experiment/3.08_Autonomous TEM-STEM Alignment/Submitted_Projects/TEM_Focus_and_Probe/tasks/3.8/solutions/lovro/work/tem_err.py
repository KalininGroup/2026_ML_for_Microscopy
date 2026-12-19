import sys, numpy as np
sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
m = tk.connect()
for seed in (101, 102):
    m.set(kV=200); info = m.challenge("tem-focus-stig", seed=seed)
    mis = m.reveal()["hidden"]["mis"]; tgt = info["target"]["df_true_nm"]
    # cancel astig with knob exactly, scan true defocus
    ax, ay = -mis["A1"][0], -mis["A1"][1]
    m.aberrations(A1=(float(np.hypot(ax, ay)), float(np.degrees(np.arctan2(ay, ax)) / 2 % 180)))
    print("seed", seed, "scherzer", tgt)
    for dft in [-300, -200, -150, -120, -100, -80, -66, -50, -30, 0, 30, 60, 100]:
        m.set(defocus_nm=dft - mis["df"])
        r = m.analyze("fit_ctf")["result"]
        print(f"  true {dft:5d}: fit {r['defocus_nm']:7.1f} err {r['defocus_nm']-dft:6.1f}  A1 {r['astigmatism_nm']:5.1f} score {r['score']:.2f} res {r['fit_resolution_A']}")
    m.end_challenge()
