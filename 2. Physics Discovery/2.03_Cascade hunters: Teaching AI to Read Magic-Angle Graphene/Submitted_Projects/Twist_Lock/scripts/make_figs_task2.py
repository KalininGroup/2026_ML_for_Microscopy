"""Figures for the write-up (Task 2): what the distortions do, scores by level, fitted vs true distortions."""
import pickle, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cascade_hunters as ch
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cascade_hunters.baseline import Baseline
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cascade_hunt.matcher import Matcher, Theory, prep, gate_to_nu, nearest_row

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/figures"); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2a6fdb", "#e8833a", "#9a9a9a"

# ---------------------------------------------------------------- 1. a hard pseudo-experiment, before and after the fit
th = Theory(); M = Matcher(th); B = Baseline()
ans = ch.dev_answers()
pick = None
for pid in ch.pseudo_ids("dev"):
    a = ans[pid]
    if a["level"] != "hard" or a["profile"] not in ("miscalibrated", "mixed"):
        continue
    pe = ch.load_pseudo(pid, "dev")
    pb = B.predict(pe["didv"], pe["gate"])
    if pb["cascade"] != a["cascade"]:
        pick = (pid, pe, pb); break
if pick is None:
    pid = next(p for p in ch.pseudo_ids("dev") if ans[p]["level"] == "hard" and ans[p]["profile"] == "miscalibrated")
    pe = ch.load_pseudo(pid, "dev"); pick = (pid, pe, B.predict(pe["didv"], pe["gate"]))
pid, pe, pb = pick
sc = M.match(pe["didv"], pe["bias"], pe["gate"], pe["meta"]["level"])
best = max(sc, key=lambda n: sc[n]["score"])
X, Vw = prep(pe["didv"], pe["bias"])
nu_nom = pe["gate"] / 9.5
g, s = sc[best]["gate"], sc[best]["shift"]
nu_fit = gate_to_nu(pe["gate"], *g)
c = th.c[best]; xg = c["w0"] + c["dw"] * np.arange(c["A"].shape[1])
I_nom = nearest_row(c["nu"], nu_nom); I_fit = nearest_row(c["nu"], nu_fit)
Y_nom = np.array([np.interp(Vw, xg, c["A"][i]) for i in I_nom]).T
Y_fit = np.array([np.interp(Vw - (s[0] + s[1] * c["nu"][i]), xg, c["A"][i]) for i in I_fit]).T
Y_nom /= Y_nom.mean(0, keepdims=True); Y_fit /= Y_fit.mean(0, keepdims=True)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
vmax = np.percentile(X, 99.5)
ax[0].pcolormesh(nu_nom, Vw, X, shading="auto", cmap="magma", vmax=vmax)
ax[0].set_title(f"pseudo-experiment {pid} (hard, {ans[pid]['profile']})\nfilling from the nominal gate calibration")
ax[1].pcolormesh(nu_nom, Vw, Y_nom, shading="auto", cmap="magma", vmax=np.percentile(Y_nom, 99.5))
ax[1].set_title(f"true cascade ({best.replace('_xi10', '')}) on the nominal axis:\nresets do not line up")
ax[2].pcolormesh(nu_nom, Vw, Y_fit, shading="auto", cmap="magma", vmax=np.percentile(Y_fit, 99.5))
ax[2].set_title(f"same cascade with the fitted gate map and tip gating\ncorrelation {sc[best]['score']:.3f}")
for a in ax:
    a.set_xlabel("nominal filling ν = V_g / 9.5 V")
    for n in range(-3, 4):
        a.axvline(n, color="w", lw=0.4, alpha=0.4)
ax[0].set_ylabel("bias (mV)")
fig.text(0.01, 0.01, f"Baseline picks {pb['cascade'].replace('_xi10', '')}; the true answer is {ans[pid]['cascade'].replace('_xi10', '')}; "
         f"we pick {best.replace('_xi10', '')}. Fitted: V_cnp {g[0]:+.2f} V, lever arm {g[1]:.3f} V/ν, c_nl {g[2]:+.3f} V/ν², "
         f"dE0 {s[0]:+.2f} meV, tip gating {s[1]:+.2f} meV/ν.", fontsize=8.5)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(OUT / "fig1_distortion_fit.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 2. near-hit rate by level
levels = ["easy", "medium", "hard"]
def rates(path):
    r = {}
    for line in open(path):
        p = line.split()
        if len(p) >= 4 and p[0] in levels and p[1] == "ALL":
            r[p[0]] = float(p[4].split("=")[1])
    return r
base = rates("results/validation/synthetic600_baseline.txt"); ours = rates("results/validation/synthetic600_main.txt")
fig, ax = plt.subplots(figsize=(5.6, 3.4))
x = np.arange(3); wbar = 0.36
b1 = ax.bar(x - wbar / 2, [base[l] for l in levels], wbar, color=GREY, label="baseline (overall 0.847)")
b2 = ax.bar(x + wbar / 2, [ours[l] for l in levels], wbar, color=BLUE, label="this work (overall 1.000)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.2f}", ha="center", fontsize=9)
ax.set_xticks(x, levels); ax.set_ylim(0.6, 1.06); ax.set_ylabel("near-hit rate")
ax.set_title("600 fresh pseudo-experiments from the official generator", fontsize=10)
ax.legend(frameon=False, loc="lower left", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "fig2_scores.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 3. fitted vs true distortions
R = pickle.load(open(sys.argv[2] if len(sys.argv) > 2 else "res101_main.pkl", "rb"))   # from scripts/eval_synthetic.py ... res101_main.pkl
keys = [("V_cnp", 0, 0, "gate offset V_cnp (V)"), ("dV_per_nu", 0, 1, "lever arm (V/ν)"), ("c_nl", 0, 2, "non-linearity c_nl (V/ν²)"),
        ("dE0", 1, 0, "bias offset dE0 (meV)"), ("gamma_tip", 1, 1, "tip gating γ (meV/ν)")]
fig, ax = plt.subplots(1, 5, figsize=(15, 3.1))
for a, (k, part, j, lab) in zip(ax, keys):
    t = np.array([r["true_params"][k] for r in R]); f = np.array([r["fit"][part][j] for r in R])
    col = [{"easy": "#7fb3ff", "medium": BLUE, "hard": "#0b2e6b"}[r["level"]] for r in R]
    a.scatter(t, f, s=6, c=col, alpha=0.7)
    lim = [min(t.min(), f.min()), max(t.max(), f.max())]
    a.plot(lim, lim, color=ORANGE, lw=1)
    a.set_xlabel("true"); a.set_title(lab, fontsize=9.5)
ax[0].set_ylabel("fitted")
plt.suptitle("Fitted instrument distortions vs the generator's hidden values (600 synthetic items; light to dark: easy, medium, hard)", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "fig3_fitted_vs_true.png", dpi=150); plt.close()
print("figures ->", OUT, "| example item", pid)
