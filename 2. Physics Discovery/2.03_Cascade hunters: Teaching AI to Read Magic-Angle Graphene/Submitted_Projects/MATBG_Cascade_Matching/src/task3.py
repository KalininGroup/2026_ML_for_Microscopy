"""Place real maps and the QMC reference in (theta, eps, w0/w1) with the frozen matcher. `twist_angle_deg` is never read here."""
import sys, json, numpy as np, matcher
matcher.SIG = np.array([0.1, .7, 1.4, 2.2, 3.2, 4.5, 6., 8.]); matcher.HI = matcher.HI.copy(); matcher.HI[5] = 8.
from matcher import Matcher, IDX, TH, EP, WW
from cascade_hunters.io import load_experiment, data_dir
def real(ds, panel, nu=(-3.9, 3.9), emax=75., emin=0.):
    e = load_experiment(ds, panel); c = e["panel_meta"]["gate_to_filling"]
    v0 = .5*(c["V_g_nu_minus4"]+c["V_g_nu_plus4"]); dv = (c["V_g_nu_plus4"]-c["V_g_nu_minus4"])/8
    n = (e["gate"]-v0)/dv; b = e["bias"]; return cut(e["didv"].astype(float), n, b, nu, emax, emin)
def cut(d, n, b, nu, emax, emin):
    j = (n >= nu[0]) & (n <= nu[1]); k = (np.abs(b) <= emax) & (np.abs(b) >= emin)
    d, n, b = d[k][:, j], n[j], b[k]; s = max(1, len(n)//90)            # bin dense gate axes to about 90 columns
    m = len(n)//s*s; return d[:, :m].reshape(len(b), -1, s).mean(2), n[:m].reshape(-1, s).mean(1), b
def qmc(nu=(-3.9, 3.9), emax=75., emin=0.):
    a = np.loadtxt(data_dir()/"theory/qmc/cascade_plot_2/aw_tot.dat"); n = np.unique(np.round(a[:, 0], 4)-12); w = np.unique(a[:, 1])
    return cut(a[:, 2].reshape(len(n), len(w)).T, n, w, nu, emax, emin)
def run(M, d, n, b): return M.fit(d, 9.5*n, b, n0=768, keep=40, pop=128, gens=25, bs=1024)
def show(tag, L, P, res):
    o = np.argsort(L)[:5]; res[tag] = dict(L=L.tolist(), best=[IDX[i]["name"] for i in o], par=P[o[0]].tolist())
    print(tag, [(IDX[i]["name"].replace("_xi10", ""), round(float(L[i]), 3)) for i in o], "cal", np.round(P[o[0]], 2), flush=True)
if __name__ == "__main__":
    M = Matcher("cuda:0"); res = {}
    for tag, kw in (("all", {}), ("E<40", dict(emax=40.)), ("E<15 (pinned)", dict(emax=15.)), ("E>15 (branches)", dict(emin=15.)), ("nu<0", dict(nu=(-3.9, -.1))), ("nu>0", dict(nu=(.1, 3.9)))):
        show("wong | "+tag, *run(M, *real("wong2020", "fig1c_low_res", **kw)), res); show("oh | "+tag, *run(M, *real("oh2021", "fig1c", **kw)), res)
    show("wong high-res | all", *run(M, *real("wong2020", "fig1c_high_res", nu=(-3.9, .1))), res)
    M.lib[..., 1] *= 3                                           # QMC file is the total f + c, so c weight 1 must be reachable (bound .35*3)
    for tag, kw in (("all", {}), ("E<40", dict(emax=40.)), ("E<15 (pinned)", dict(emax=15.)), ("E>15 (branches)", dict(emin=15.))): show("qmc | "+tag, *run(M, *qmc(**kw)), res)
    json.dump(res, open("results/task3.json", "w"))
