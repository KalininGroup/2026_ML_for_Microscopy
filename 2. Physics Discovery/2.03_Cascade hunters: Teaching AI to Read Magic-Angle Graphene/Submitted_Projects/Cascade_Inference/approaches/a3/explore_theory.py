"""E1 (exploratory, theory only): summarize the IPT grid and clean nominal renders.

Prints index coverage, the energy grid, and for a few cascades the dominant low-energy ridge per filling column
of a clean render on the nominal Wong-low grid. No training, tuning, dev or blind data are read.
Run: .venv/bin/python approaches/a3/explore_theory.py
"""
import sys
from collections import Counter

import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import Grid, make_pseudo, nuisance_off

idx = ch.theory_index()
print("n cascades", len(idx))
print("theta x r:", sorted(Counter((r["theta"], r["w0w1"]) for r in idx).items()))
print("eps values:", sorted(Counter(r["eps"] for r in idx).items()))
print("T_K:", sorted(Counter(r["T_K"] for r in idx).items()), "nu_max:", sorted(Counter(r["nu_max"] for r in idx).items()))
print("n_points:", sorted(Counter(r["n_points"] for r in idx).items()))
c = ch.load_theory(idx[0]["name"])
print("w range", c.w[0], c.w[-1], "dw", np.diff(c.w)[:3], "n_w", len(c.w), "nu", c.nu[:5], "...", c.nu[-5:], len(c.nu))
g = Grid.like("wong2020-low")
names = sys.argv[1:] or ["th1.04_xi10_eps4", "th1.04_xi10_eps10", "th1.00_xi10_eps6", "th1.08_xi10_eps6",
                         "th1.04_w0.7_xi10_eps6", "th1.04_w0.9_xi10_eps6"]
for name in names:
    cas = ch.load_theory(name)
    pe = make_pseudo(cas, nuisance_off(), Grid(g.bias, g.gate), max_nu_gap=0.151, noise=False)
    M, V, G = pe["didv"], pe["bias"], pe["gate"]
    sel = np.abs(V) <= 60
    E = V[sel]
    Ms = M[sel]
    top = E[np.argmax(Ms, 0)]
    nu = G / 9.5
    print(f"\n{name}: n_gate={len(G)} gate {G[0]}..{G[-1]}  didv range {M.min():.3g}..{M.max():.3g}")
    pos = nu >= -0.01
    print(" nu  :", " ".join(f"{x:5.2f}" for x in nu[pos]))
    print(" Etop:", " ".join(f"{x:5.1f}" for x in top[pos]))
    # second-highest local maximum energy per column (crude)
    sec = []
    for j in np.where(pos)[0]:
        col = Ms[:, j]
        pk = np.where((col[1:-1] > col[:-2]) & (col[1:-1] >= col[2:]))[0] + 1
        pk = pk[np.argsort(col[pk])[::-1]][:3]
        sec.append("/".join(f"{E[k]:.0f}" for k in sorted(pk)))
    print(" peaks:", " ".join(sec))
