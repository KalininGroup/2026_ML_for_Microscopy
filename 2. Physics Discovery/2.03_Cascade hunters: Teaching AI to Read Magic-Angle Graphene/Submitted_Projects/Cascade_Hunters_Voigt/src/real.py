"""Task 3: blind fits of the real experiments (and of the CT-QMC reference) against the 86 IPT grid cascades.
Spectral maps: template fit with free gate calibration / bias offset / tip gating / broadening (fit.py), column bootstrap
for uncertainty. mu(nu) and dmu/dn curves: direct comparison with the solver's mu(nu) of every grid cascade."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from cascade_hunters.features import ridge
from fit import Library, fit_map, render_best, prep
OUT = common.SOL; D = common.DATA
lib = Library(variants=((0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (10.0, 0.0), (3.0, 0.3), (6.0, 0.3), (10.0, 0.3))); idx = {r["name"]: r for r in ch.theory_index()}

def subsample(didv, nu, maxcols=160):
    if didv.shape[1] <= maxcols:
        return didv, nu
    k = int(np.ceil(didv.shape[1] / maxcols)); n = didv.shape[1] // k * k
    return didv[:, :n].reshape(didv.shape[0], -1, k).mean(2), nu[:n].reshape(-1, k).mean(1)

def spectral_panels():
    P = []
    for ds, pn in [("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"), ("wong2020", "fig3a"), ("oh2021", "fig1c"),
                   ("choi2021natphys", "fig4a"), ("zhang2026", "fig1b"), ("xiao2026", "fig4a"), ("xiao2026", "fig4b")]:
        e = ch.load_experiment(ds, pn); pm = e["panel_meta"]
        if "nu_2d" in e:
            nu = np.nanmean(e["nu_2d"], 0)
        else:
            nu = gate_to_nu(e["gate"], pm)
        didv = np.nan_to_num(np.asarray(e["didv"], float))
        o = np.argsort(nu); nu, didv = nu[o], didv[:, o]
        keep = (nu >= -4.2) & (nu <= 4.2); nu, didv = nu[keep], didv[:, keep]
        didv, nu = subsample(didv, nu)
        P.append(dict(dataset=ds, panel=pn, bias=np.asarray(e["bias"], float), nu=nu, didv=didv,
                      theta_meas=pm.get("twist_angle_deg"), emax=min(60.0, 0.98 * np.abs(e["bias"]).max())))
    return P

def qmc_panel():
    a = np.loadtxt(f"{D}/theory/qmc/cascade_plot_2/aw_tot.dat")
    nu = np.unique(np.round(a[:, 0] - 12, 4)); w = np.unique(a[:, 1])
    A = a[:, 2].reshape(len(nu), len(w))
    sel = np.abs(w) <= 75; wb = w[sel]
    nus = nu[::4]                                           # 0.1 steps
    M = A[::4][:, sel].T
    bias = np.arange(-74.8, 75, 0.8); M = np.array([np.interp(bias, wb, c) for c in M.T]).T
    return dict(dataset="qmc_reference", panel="cascade_plot_2", bias=bias, nu=nus, didv=M, theta_meas=None, emax=60.0)

def bootstrap(lib, best, P, n_boot=200, seed=0):
    """Fix each candidate's best nuisance; resample gate columns (blocks of 5) and re-rank."""
    Y, _ = prep(P["didv"], P["bias"], P["emax"])
    maps = np.stack([render_best(lib, best, i, P["bias"], P["nu"], P["emax"])[0] for i in range(len(best["names"]))])
    rng = np.random.default_rng(seed); J = Y.shape[1]; blocks = np.arange(0, J, 5); wins = []
    for _ in range(n_boot):
        cols = np.concatenate([np.arange(b, min(b + 5, J)) for b in rng.choice(blocks, len(blocks))])
        y = Y[:, cols].ravel(); y = (y - y.mean()) / np.linalg.norm(y - y.mean())
        X = maps[:, :, cols].reshape(len(maps), -1); X = X - X.mean(1, keepdims=True)
        wins.append(int(np.argmax(X @ y / np.linalg.norm(X, axis=1))))
    return np.array(wins), maps, Y

def fit_spectral(P, tag):
    b = fit_map(lib, P["didv"], P["bias"], P["nu"], emax=P["emax"], mode="pseudo" if P["dataset"] == "qmc_reference" else "real",
                n_rand=512, n_ref=3)
    wins, maps, Y = bootstrap(lib, b, P)
    th = np.array([idx[n]["theta"] for n in b["names"]]); ep = np.array([idx[n]["eps"] for n in b["names"]])
    ww = np.array([idx[n]["w0w1"] for n in b["names"]])
    o = np.argsort(-b["corr"]); i = o[0]
    res = dict(dataset=P["dataset"], panel=P["panel"], kind="spectral map (template fit)", best=b["names"][i],
               theta=th[i], eps=ep[i], w0w1=ww[i], corr=float(b["corr"][i]),
               theta_boot_mean=float(th[wins].mean()), theta_sigma=float(max(th[wins].std(), 0.01)),
               eps_boot_mean=float(ep[wins].mean()), eps_sigma=float(max(ep[wins].std(), 0.5)),
               w0w1_boot_mode=float(pd.Series(ww[wins]).mode()[0]), boot_best_share=float(np.mean(wins == i)),
               top5=[(b["names"][j], round(float(b["corr"][j]), 4)) for j in o[:5]],
               corr_gap_to_2nd=float(b["corr"][o[0]] - b["corr"][o[1]]),
               corr_best_eps4=float(max(b["corr"][ep == 4])), corr_best_eps10=float(max(b["corr"][ep == 10])),
               nuisance={k: float(b[k][i]) for k in ("V_cnp", "dV", "c_nl", "dE0", "gamma")},
               variant=dict(zip(("sigma_E", "r_cf"), lib.variants[b["var"][i]])), theta_measured=P["theta_meas"])
    # where theory fails: residual of the best fit
    M = maps[i]; R = Y - M
    bb = P["bias"][np.abs(P["bias"]) <= P["emax"]]
    col_corr = np.array([np.corrcoef(Y[:, j], M[:, j])[0, 1] for j in range(Y.shape[1])])
    rd, rt = ridge(Y, bb), ridge(M, bb)
    res["mean_col_corr"] = float(np.nanmean(col_corr))
    res["worst_nu_ranges"] = [float(x) for x in P["nu"][np.argsort(col_corr)[:5]]]
    res["ridge_rmse_meV"] = float(np.sqrt(np.mean((rd - rt) ** 2)))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    ext = [P["nu"][0], P["nu"][-1], bb[0], bb[-1]]
    for a, (Z, t) in zip(ax[:3], [(Y, "data (prepared)"), (M, f"best: {b['names'][i]}"), (R, "residual data - theory")]):
        a.imshow(Z, aspect="auto", origin="lower", extent=ext, cmap="RdBu_r" if "resid" in t else "magma",
                 vmin=(-np.abs(R).max() if "resid" in t else 0), vmax=(np.abs(R).max() if "resid" in t else np.percentile(Y, 99.5)))
        a.set_title(t, fontsize=9); a.set_xlabel("nominal nu"); a.set_ylabel("bias (mV)")
    ax[1].plot(P["nu"], rt, "c.", ms=2); ax[0].plot(P["nu"], rd, "c.", ms=2)
    ax[3].plot(P["nu"], col_corr, "k-"); ax[3].set_ylim(min(-0.2, np.nanmin(col_corr) - 0.05), 1); ax[3].set_xlabel("nominal nu"); ax[3].set_ylabel("per-column corr")
    ax[3].set_title(f"corr {res['corr']:.3f}; theta_meas={P['theta_meas']}", fontsize=9)
    fig.suptitle(f"{P['dataset']} {P['panel']}: blind fit theta={th[i]:.2f} eps={ep[i]:.0f} w0/w1={ww[i]}", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/figures/real_{tag}.png", dpi=90); plt.close(fig)
    # full ranking table
    pd.DataFrame(dict(cascade=b["names"], theta=th, eps=ep, w0w1=ww, corr=b["corr"], **{k: b[k] for k in ("V_cnp", "dV", "c_nl", "dE0", "gamma")})
                 ).sort_values("corr", ascending=False).to_csv(f"{OUT}/predictions/real_fits/{tag}_ranking.csv", index=False)
    return res

def theory_mu():
    out = {}
    for n in lib.names:
        r = np.load(f"{D}/theory/ipt/{n}.npz"); nu, mu = r["nu"], r["mu"] - r["mu"][np.argmin(np.abs(r["nu"]))]
        out[n] = (np.concatenate([-nu[::-1][:-1], nu]), np.concatenate([-mu[::-1][:-1], mu]))
    return out

def fit_mu_curves():
    TM = theory_mu(); rows = []
    curves = []
    for f, lab in [("xiao2026/mu_0p98deg", 0.98), ("xiao2026/mu_1p13deg", 1.13)]:
        r = np.load(f"{D}/experiment/{f}.npz"); curves.append((f, r["nu"], r["mu_meV"], lab, "mu"))
    r = np.load(f"{D}/experiment/zhang2026/fig2c_mu.npz"); curves.append(("zhang2026/fig2c_mu(T=4.6K)", r["nu"], r["mu_meV"][0], 1.06, "mu"))
    r = np.load(f"{D}/experiment/yu2022/fig1c.npz"); s = r["source_row"] <= 1570
    curves.append(("yu2022/fig1c_dmu_dn", r["nu"][s], r["dmu_dn"][s], None, "dmudn"))
    fig, axs = plt.subplots(1, len(curves), figsize=(5 * len(curves), 3.6))
    for ax, (name, nu, y, tm, kind) in zip(axs, curves):
        o = np.argsort(nu); nu, y = nu[o], y[o]; m = (nu >= -3.95) & (nu <= 3.95) & np.isfinite(y); nu, y = nu[m], y[m]
        g = np.round(nu, 2); ug = np.unique(g); y = np.array([y[g == u].mean() for u in ug]); nu = ug   # bin to 0.01
        sc = {}
        for n, (tn, tmu) in TM.items():
            t = np.interp(nu, tn, tmu)
            if kind == "mu":     # meV; free offset + linear-in-nu term (mu is defined up to a constant, and the
                                 # geometric-capacitance / uniform Hartree slope differs between device and model)
                d = y - t; A = np.stack([np.ones_like(nu), nu], 1); d = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
                sc[n] = float(np.sqrt(np.mean(d ** 2)))
            else:                # dmu/dn: shape only (unknown density units) -> 1 - Pearson corr of dmu/dnu
                dt = np.gradient(t, nu); sc[n] = float(1 - np.corrcoef(dt, y)[0, 1])
        o2 = sorted(sc, key=sc.get); b = o2[0]
        rows.append(dict(dataset=name.split("/")[0], panel=name.split("/")[1], kind=f"{kind}(nu) curve", best=b,
                         theta=idx[b]["theta"], eps=idx[b]["eps"], w0w1=idx[b]["w0w1"],
                         metric=("rms_meV" if kind == "mu" else "1-corr"), score=sc[b],
                         top5=[(n, round(sc[n], 3)) for n in o2[:5]], theta_measured=tm,
                         eps_range_within_10pct=sorted({idx[n]["eps"] for n in o2 if sc[n] <= 1.1 * sc[b]}),
                         theta_range_within_10pct=sorted({idx[n]["theta"] for n in o2 if sc[n] <= 1.1 * sc[b]})))
        tn, tmu = TM[b]; t = np.interp(nu, tn, tmu)
        if kind == "mu":
            A = np.stack([np.ones_like(nu), nu], 1); cf = np.linalg.lstsq(A, y - t, rcond=None)[0]
            ax.plot(nu, y - A @ cf, "k-", lw=1, label="data - (a + b nu)"); ax.plot(nu, t, "r-", lw=1, label=f"IPT {b}")
            ax.set_ylabel("mu (meV)")
        else:
            dt = np.gradient(t, nu); ax.plot(nu, (y - y.mean()) / y.std(), "k-", lw=1, label="data (z-scored)")
            ax.plot(nu, (dt - dt.mean()) / dt.std(), "r-", lw=1, label=f"IPT {b}"); ax.set_ylabel("dmu/dn (z)")
        ax.set_xlabel("nu"); ax.set_title(name, fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/figures/real_mu_curves.png", dpi=90); plt.close(fig)
    return rows

if __name__ == "__main__" and "--mu-only" in sys.argv:
    prev = [r for r in json.load(open(f"{OUT}/predictions/real_fits/real_fits.json")) if "curve" not in r["kind"]]
    results = prev + fit_mu_curves()
    json.dump(results, open(f"{OUT}/predictions/real_fits/real_fits.json", "w"), indent=1, default=float)
    cols = ["dataset", "panel", "kind", "best", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "corr", "score", "theta_measured"]
    pd.DataFrame(results).reindex(columns=cols).to_csv(f"{OUT}/predictions/real_fits/real_fits_summary.csv", index=False)
    print(pd.DataFrame(results).reindex(columns=cols).to_string()); sys.exit()

if __name__ == "__main__":
    import os; os.makedirs(f"{OUT}/predictions/real_fits", exist_ok=True)
    results = []
    for P in spectral_panels() + [qmc_panel()]:
        tag = f"{P['dataset']}_{P['panel']}"; print("fitting", tag, P["didv"].shape, flush=True)
        r = fit_spectral(P, tag); print(json.dumps({k: r[k] for k in ("best", "corr", "theta_boot_mean", "theta_sigma", "eps_sigma", "theta_measured")}), flush=True)
        results.append(r)
    results += fit_mu_curves()
    json.dump(results, open(f"{OUT}/predictions/real_fits/real_fits.json", "w"), indent=1, default=float)
    cols = ["dataset", "panel", "kind", "best", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "corr", "score", "theta_measured"]
    pd.DataFrame(results).reindex(columns=cols).to_csv(f"{OUT}/predictions/real_fits/real_fits_summary.csv", index=False)
    print(pd.DataFrame(results).reindex(columns=cols).to_string())
