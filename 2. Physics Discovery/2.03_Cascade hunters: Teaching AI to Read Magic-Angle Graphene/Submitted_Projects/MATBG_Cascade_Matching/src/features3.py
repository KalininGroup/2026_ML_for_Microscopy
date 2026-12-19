"""Calibration-free cascade features for IPT grid, QMC reference, Wong 2020, Oh 2021. No twist angle is read.
gap0  : E(+) - E(-) of the two branches at charge neutrality (a bias offset cancels)
pinned: share of 0.15<|nu|<3 where the strongest peak within 40 meV lies within 4 meV of E_F
reset : for each |nu|=1,2 the filling after it where the zero-bias signal is smallest, minus the integer"""
import csv, json, numpy as np
from scipy.ndimage import gaussian_filter1d
from cascade_hunters.io import load_theory, theory_index
from task3 import real, qmc
NU = np.round(np.arange(-3.6, 3.601, .05), 3); E = np.arange(-40, 39.6, .5)
def grid(d, nu, b, s=2.0):
    x = np.array([np.interp(E, b, c) for c in gaussian_filter1d(d, s/(b[1]-b[0]), axis=0).T]); return x[np.abs(nu[None]-NU[:, None]).argmin(1)].T
def feats(d, nu, b, s=2.0):
    g = grid(d, nu, b, s); c = g[:, np.abs(NU) <= .11].mean(1); up, dn = E > 3, E < -3
    ep, en = E[up][c[up].argmax()], E[dn][c[dn].argmax()]
    r = E[g.argmax(0)]; z = np.abs(NU); use = (z > .15) & (z < 3); out = dict(gap0=ep-en, e_plus=ep, e_minus=en, pinned=float((np.abs(r[use]) <= 4).mean()))
    z0 = g[np.abs(E) <= 1.5].mean(0)/g.mean(0); z0 = gaussian_filter1d(z0, 1.)
    for sg, n in ((1, "pos"), (-1, "neg")):
        for k in (1, 2):
            j = np.where((sg*NU >= k-.35) & (sg*NU <= k+.5))[0]; i = j[z0[j].argmin()]; out[f"reset_{n}{k}"] = float(sg*NU[i]-k) if i not in (j[0], j[-1]) else float("nan")
    return out
if __name__ == "__main__":
    rows = []
    for r in theory_index():
        t = load_theory(r["name"]); k = np.abs(t.w) <= 80; rows.append(dict(name=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], **feats(t.Af.T[k], t.nu, t.w[k])))
    X = [("QMC (true ~1.05/6/0.8)", qmc()), ("Wong 2020", real("wong2020", "fig1c_low_res")), ("Oh 2021", real("oh2021", "fig1c"))]
    for n, x in X: rows.append(dict(name=n, theta="", eps="", w0w1="", **feats(*x)))
    csv.DictWriter(f := open("results/features.csv", "w"), rows[0].keys()).writeheader(); csv.DictWriter(f, rows[0].keys()).writerows(rows); f.close()
    fm = lambda r: {k: round(v, 2) for k, v in r.items() if isinstance(v, float) and k not in ("theta", "eps", "w0w1")}
    for r in rows[-3:]: print(r["name"], fm(r))
    for r in rows[:-3]:
        if r["w0w1"] == .8 and r["theta"] in (1.0, 1.04, 1.06, 1.1) and r["eps"] in (4, 6, 8, 10): print(r["name"], fm(r))
    A = np.array([[1, 1/r["eps"], r["theta"]-1.05, r["w0w1"]-.8] for r in rows[:-3]]); y = np.array([r["gap0"] for r in rows[:-3]])
    c, *_ = np.linalg.lstsq(A, y, rcond=None); print("gap0 = %.1f + %.1f/eps + %.1f dtheta + %.1f dw" % tuple(c), "rms", round(float(np.std(y-A@c)), 2))
    for r in rows[-3:]: print(r["name"], "IPT-equivalent eps from gap0 at 1.05/0.8:", round(c[1]/(r["gap0"]-c[0]), 2) if r["gap0"] > c[0] else "outside")
