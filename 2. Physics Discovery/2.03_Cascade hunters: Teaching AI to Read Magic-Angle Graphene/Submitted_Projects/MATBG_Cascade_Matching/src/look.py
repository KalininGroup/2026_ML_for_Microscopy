import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from cascade_hunters.io import load_theory
from task3 import real, qmc
def col(d): return d/np.abs(d).mean(0, keepdims=True)
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
t = load_theory("th1.06_xi10_eps6"); k = np.abs(t.w) <= 75; t2 = load_theory("th1.00_w0.9_xi10_eps10")
P = [("Wong", *real("wong2020", "fig1c_low_res")), ("Oh", *real("oh2021", "fig1c")), ("QMC", *qmc()), ("IPT 1.06/6/0.8 f+c", (t.Af+t.Ac).T[k], t.nu, t.w[k]), ("IPT 1.06/6/0.8 f", t.Af.T[k], t.nu, t.w[k]), ("IPT 1.00/10/0.9 f+c", (t2.Af+t2.Ac).T[k], t2.nu, t2.w[k])]
for a, (n, d, nu, b) in zip(ax.flat, P):
    m = col(d); a.pcolormesh(nu, b, m, vmin=0, vmax=np.percentile(m, 99), shading="nearest"); a.set_title(n); a.set_ylim(-60, 60)
plt.tight_layout(); plt.savefig("results/look.png", dpi=70)
