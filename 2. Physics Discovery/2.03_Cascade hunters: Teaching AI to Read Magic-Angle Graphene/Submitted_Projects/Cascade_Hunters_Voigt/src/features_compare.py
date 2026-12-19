"""Task 1 (compare): pinned-window fraction and number of resets, IPT grid vs CT-QMC reference vs real STM maps.
Features from cascade_hunters.features (ridge within |E|<=60 meV after 1 meV smoothing; pinned = |ridge|<=4 meV)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cascade_hunters as ch
from cascade_hunters.features import pinned, resets
from real import spectral_panels, qmc_panel
O = common.SOL
def feats(M, E, nu, sel=None):
    m = (np.abs(nu) <= 3.9) if sel is None else sel
    M, nu = M[:, m], nu[m]
    return dict(pinned_frac=float(pinned(M, E).mean()), n_resets=len(resets(M, E, nu)), nu_span=float(nu.max() - nu.min()))
grid = []
for r in ch.theory_index():
    c = ch.load_theory(r["name"]); s = np.abs(c.w) <= 75
    grid.append(dict(name=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], **feats((c.Af[:, s]).T, c.w[s], c.nu)))
q = qmc_panel(); fq = feats(q["didv"], q["bias"], q["nu"])
real = []
for P in spectral_panels():
    sel = (np.abs(P["nu"]) <= 3.9)
    real.append(dict(dataset=P["dataset"], panel=P["panel"], **feats(np.clip(P["didv"], 0, None), P["bias"], P["nu"], sel)))
out = dict(ipt_grid=grid, qmc_cascade_plot_2=fq, real=real)
json.dump(out, open(O + "/predictions/features_compare.json", "w"), indent=1)
# figures/pinned_fraction.png is drawn by make_figures.py
print("QMC", fq); print("IPT range", min(x["pinned_frac"] for x in grid), max(x["pinned_frac"] for x in grid))
for x in real: print(x)
