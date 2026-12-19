"""E2 (exploratory): render clean nominal theory maps and a few training draws [0, 1032) to PNG for inspection.

Run: .venv/bin/python approaches/a3/explore_maps.py <out.png>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
import cascade_hunters as ch
from cascade_hunters.forward import Grid, make_pseudo, nuisance_off

sys.path.insert(0, ".")
from src.synthetic import training


def prep(didv, bias):
    sel = np.abs(bias) <= 60
    M = np.clip(didv[sel], 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    return gaussian_filter1d(M, 1.5 / (bias[1] - bias[0]), axis=0), bias[sel]


panels = []
g = Grid.like("wong2020-low")
for name in ["th1.04_xi10_eps4", "th1.04_xi10_eps6", "th1.04_xi10_eps8", "th1.04_xi10_eps10",
             "th1.00_xi10_eps6", "th1.06_xi10_eps6", "th1.08_xi10_eps6", "th1.10_xi10_eps6",
             "th1.04_w0.7_xi10_eps6", "th1.04_w0.9_xi10_eps6", "th1.08_w0.7_xi10_eps4", "th1.00_w0.9_xi10_eps10"]:
    pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid(g.bias, np.arange(-38, 38.01, 0.25)),
                     max_nu_gap=0.151, noise=False)
    panels.append((name, pe["bias"], pe["gate"], pe["didv"]))
seen = set()
for i in range(48):
    s, t = training(i)
    key = (t["profile"], t["level"])
    if t["level"] == "hard" and key not in seen:
        seen.add(key)
        panels.append((f"train{i} {t['profile']} hard th{t['theta']} eps{t['eps']:g} r{t['w0w1']}",
                       s["bias"], s["gate"], s["didv"]))
fig, axes = plt.subplots(4, 4, figsize=(20, 18))
for ax, (title, b, gt, d) in zip(axes.ravel(), panels):
    M, E = prep(d, b)
    ax.pcolormesh(gt, E, M, shading="nearest", cmap="magma", vmax=np.percentile(M, 99))
    for x in (-28, 28):
        ax.axvline(x, color="c", lw=0.5)
    for k in range(-4, 5):
        ax.axvline(9.5 * k, color="w", lw=0.3, ls=":")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("gate (V)"); ax.set_ylabel("bias (mV)")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=60)
