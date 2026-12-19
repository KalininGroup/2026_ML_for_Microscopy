import sys, numpy as np
sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
from tem_lib import *
m = tk.connect(); m.set(kV=200); info = m.challenge("tem-focus-stig", seed=107)
mis = m.reveal()["hidden"]["mis"]; print(mis, info["target"])
Cs = cs_from_scherzer(info["target"]["df_true_nm"])
for a1knob in [(0, 0), "cancel"]:
    if a1knob == "cancel":
        ax, ay = -mis["A1"][0], -mis["A1"][1]; m.aberrations(A1=(float(np.hypot(ax, ay)), float(np.degrees(np.arctan2(ay, ax)) / 2 % 180)))
    else: m.aberrations(A1=a1knob)
    print(m.aberrations())
    ser = (-140, -110, -80, -50); knobs = [t - mis["df"] for t in ser]; imgs = []
    for k in knobs:
        m.set(defocus_nm=k); print("knob", k, "state", m.state()["defocus_nm"]); imgs.append(np.asarray(m.acquire().image, float))
    x, c = fit_series(imgs, knobs, Cs, (mis["df"] + 3, 0, 0) if a1knob == "cancel" else (mis["df"] + 3, mis["A1"][0] + 2, mis["A1"][1] - 2))
    print(a1knob, x, c)
