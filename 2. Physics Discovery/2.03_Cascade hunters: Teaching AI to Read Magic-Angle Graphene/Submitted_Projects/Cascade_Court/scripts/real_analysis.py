"""Blind fits of the real STM cascade maps and the tests of where the theory fails.

    python scripts/real_analysis.py --temperature <T from submission/metrics.json> --out results/real.json

For every panel: fit all 86 IPT grid cascades plus two CT-QMC references (unstrained, 0.15 % strained) with the
same instrument-nuisance search as the pseudo-experiments (wider ranges); posterior over the IPT grid with the
temperature calibrated on synthetic maps; posterior-predictive replicates through the organisers' forward model
for a per-column and a per-energy null band; electron side and hole side fitted separately. The twist angle the
authors report is read only at the end, for the comparison.
"""
import argparse, base64, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from court.library import Bank
from court.match import Matcher, Hypotheses, prep
from court.real import (REAL, PANELS, load_panel, compare_grid, best_template, column_rho, ppc, energy_profile,
                        theory_frame_data, theory_frame_model, cascade_features)
from court.qmc import load_qmc
from court import posterior as P

EDGES = np.arange(-40.5, 40.51, 1.0)


def q8(M, symmetric=False):
    """uint8 encoding of a map for the web page (rows: bias, columns: filling)."""
    M = np.asarray(M, float)
    if symmetric:
        a = np.nanpercentile(np.abs(M), 99) or 1.0
        lo, hi = -a, a
    else:
        lo, hi = np.nanpercentile(M, 1), np.nanpercentile(M, 99.5)
    Q = np.clip(np.round((M - lo) / (hi - lo + 1e-12) * 255), 0, 255).astype(np.uint8)
    return dict(b64=base64.b64encode(Q.tobytes()).decode(), lo=float(lo), hi=float(hi))


def autocorr_len(R, kmax=30):
    """Integrated autocorrelation length (in bias points) of residual columns R (nV, J), averaged over columns."""
    R = R - R.mean(0, keepdims=True)
    v = (R * R).sum(0)
    ok = v > 0
    acf = [1.0]
    for k in range(1, kmax):
        c = (R[k:, ok] * R[:-k, ok]).sum(0) / v[ok]
        m = float(np.mean(c))
        if m <= 0:
            break
        acf.append(m)
    return float(1 + 2 * sum(acf[1:]))


def column_evidence(bank, fit, M, idx):
    """Per-column evidence -log(1 - rho^2) of each cascade in idx at its own best hypothesis: (len(idx), J)."""
    out = []
    for c in idx:
        inf = fit["info"][c]
        if inf is None:
            out.append(np.zeros(M.shape[1]))
            continue
        rho = column_rho(M, bank.template(c, inf["variant"], inf["rows"], inf["shifts"]))
        out.append(-np.log1p(-rho ** 2))
    return np.array(out)


def block_bootstrap(Fc, nG, B=2000, block=5, seed=0):
    """Resample the map's columns in contiguous blocks (fillings are correlated) and refind the best grid cascade.

    Returns how often each grid cascade wins, and every cascade's evidence minus the best grid cascade's, per draw.
    This measures uncertainty from the data themselves, without trusting the model's likelihood, which is
    misspecified on real maps."""
    rng = np.random.default_rng(seed)
    C, J = Fc.shape
    nb = int(np.ceil(J / block))
    starts = rng.integers(0, J - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :J]
    S = np.stack([Fc[:, row].sum(1) for row in idx], 1)                 # (C, B)
    best = S[:nG].argmax(0)
    freq = np.bincount(best, minlength=nG) / B
    return freq, S - S[:nG].max(0, keepdims=True)


def near(a, b):
    return abs(a[0] - b[0]) <= 0.021 and abs(a[1] - b[1]) <= 1.0001 and abs(a[2] - b[2]) < 1e-6


def fit_cols(bank, panel, cols, cfg=REAL):
    hyp = Hypotheses(cfg, gates=panel["gate"][cols])
    m = Matcher(bank, hyp)
    return m.fit(panel["didv"][:, cols], panel["bias"], panel["gate"][cols], kept=False)


def describe(bank, i):
    t, e, w = bank.labels[i]
    return dict(name=bank.names[i], theta=float(t), eps=float(e), w0w1=float(w))


def redraw_maps(path, emax_default=50.0, highpass=10.0):
    """Rebuild the three maps of every panel of an existing results file from its stored best fit (no new search)."""
    R = json.load(open(path))
    banks = {}
    from court.match import frange
    for r in R["panels"]:
        panel = load_panel(r["dataset"], r["panel"])
        emax = min(panel["emax"], R.get("emax", emax_default))
        key = round(emax, 1)
        if key not in banks:
            banks[key] = Bank(compare_grid(emax), REAL["shifts"], highpass=R.get("highpass", highpass))
        bank = banks[key]
        ci = bank.names.index(r["fit"]["best"]["name"])
        nr = bank.nu_rows[ci]
        rows = [int(np.argmin(np.abs(nr - v))) for v in r["nu_fit"]]
        step = REAL["shifts"][1] - REAL["shifts"][0]
        d = r["fit"]["dE0"] + r["fit"]["gamma"] * nr[rows]
        shifts = REAL["shifts"][0] + step * np.clip(np.round((d - REAL["shifts"][0]) / step), 0, len(REAL["shifts"]) - 1)
        M = prep(panel["didv"], panel["bias"], bank.V, bank.highpass)
        Tc = bank.template(ci, r["fit"]["variant"], rows, shifts)
        rho = column_rho(M, Tc)
        assert np.allclose(1 - rho ** 2, r["misfit"]["data"], atol=2e-3), "stored fit not reproduced"
        r["maps"] = dict(data=q8(M), theory=q8(Tc), resid=q8(M - rho[None, :] * Tc, symmetric=True))
        r["columns"] = dict(rows=rows, shifts=[float(x) for x in shifts], cascade=ci)
        print(r["panel"], "maps redrawn; misfit reproduced")
    Path(path).write_text(json.dumps(R))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--maps-only":
        return redraw_maps(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--out", default="results/real.json")
    ap.add_argument("--n_rep", type=int, default=40)
    ap.add_argument("--panels", default="all")
    ap.add_argument("--emax", type=float, default=50.0, help="mV: compared window for real maps")
    ap.add_argument("--highpass", type=float, default=10.0, help="meV: background removal for real maps")
    a = ap.parse_args()
    T = a.temperature
    qmc = [(k, load_qmc(k), (1.05, 6.0, 0.8)) for k in ("qmc_unstrained", "qmc_strained")]
    banks, out = {}, []
    sel = PANELS if a.panels == "all" else [p for p in PANELS if f"{p[0]}/{p[1]}" in a.panels.split(",")]
    for ds, pn, label in sel:
        t0 = time.time()
        panel = load_panel(ds, pn)
        emax = min(panel["emax"], a.emax)
        key = round(emax, 1)
        if key not in banks:
            banks[key] = Bank(compare_grid(emax), REAL["shifts"], extra=qmc, highpass=a.highpass)
        bank = banks[key]
        nG = bank.n_grid
        J = panel["didv"].shape[1]
        allc = np.arange(J)
        fit = fit_cols(bank, panel, allc)
        L = fit["L"]
        ci = int(np.nanargmax(L[:nG]))
        info = fit["info"][ci]
        M = prep(panel["didv"], panel["bias"], bank.V, bank.highpass)
        Tc = best_template(bank, ci, info)
        rho = column_rho(M, Tc)
        resid = M - rho[None, :] * Tc
        mis = 1 - rho ** 2
        rep_mis, rep_res = ppc(bank, ci, info, panel, n_rep=a.n_rep, seed=1)
        tau_data, tau_rep = autocorr_len(resid), float(np.median([autocorr_len(R) for R in rep_res]))
        # uncertainty on a real map: block bootstrap over fillings (the likelihood is misspecified here)
        Fc = column_evidence(bank, fit, M, range(len(bank.names)))
        assert np.allclose(Fc.sum(1)[np.isfinite(L)], L[np.isfinite(L)], rtol=1e-3, atol=1e-2), "column evidence != search"
        p, dL_boot = block_bootstrap(Fc, nG, seed=2)
        t, e, w = bank.labels[ci]
        dec = dict(theta=float(t), eps=float(e), w0w1=float(w), p_map=float(p[ci]), map_index=ci, hedged=False)
        summ = P.summarize(p, bank.labels[:nG])
        qmc_boot = {}
        for k in ("qmc_unstrained", "qmc_strained"):
            d = dL_boot[bank.names.index(k)]
            qmc_boot[k] = dict(lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p_better=float((d > 0).mean()))
        d_su = dL_boot[bank.names.index("qmc_strained")] - dL_boot[bank.names.index("qmc_unstrained")]
        qmc_boot["strained_minus_unstrained"] = dict(lo=float(np.percentile(d_su, 2.5)), hi=float(np.percentile(d_su, 97.5)),
                                                     p_better=float((d_su > 0).mean()))
        p_col = (rep_mis >= mis[None, :]).mean(0)
        G_data = float(-np.log1p(-rho ** 2).sum())
        G_rep = (-np.log1p(-(1 - rep_mis))).sum(1)
        p_global = float(((G_rep <= G_data).sum() + 1) / (len(G_rep) + 1))
        # filling of each column under the fitted gate map
        nu_fit = np.array([bank.nu_rows[ci][r] for r in info["rows"]])
        hole, elec = panel["nu_nominal"] < -0.25, panel["nu_nominal"] > 0.25
        prof = {}
        for side, s in (("hole", hole), ("elec", elec)):
            d = energy_profile(resid, bank.V, info["shifts"], s, EDGES)
            reps = np.array([energy_profile(R, bank.V, info["shifts"], s, EDGES) for R in rep_res])
            prof[side] = dict(y=d.tolist(), lo=np.nanpercentile(reps, 2.5, 0).tolist(), hi=np.nanpercentile(reps, 97.5, 0).tolist())
        # electron and hole sides fitted on their own
        eh, eh_L, eh_freq = {}, {}, {}
        for side, s in (("hole", hole), ("elec", elec)):
            cols = np.where(s)[0]
            if len(cols) < 8:                                  # this panel does not cover that side
                continue
            fs = fit_cols(bank, panel, cols)
            eh_L[side] = [float(x) for x in fs["L"]]
            Fh = column_evidence(bank, fs, M[:, cols], range(nG))
            ps, _ = block_bootstrap(Fh, nG, seed=3)
            eh_freq[side] = ps
            ib = int(np.nanargmax(fs["L"][:nG]))
            tb, eb, wb = bank.labels[ib]
            eh[side] = dict(decision=dict(theta=float(tb), eps=float(eb), w0w1=float(wb), p_map=float(ps[ib])),
                            summary=P.summarize(ps, bank.labels[:nG]),
                            best=describe(bank, ib),
                            L_qmc={k: float(fs["L"][bank.names.index(k)]) for k in ("qmc_unstrained", "qmc_strained")},
                            L_ipt_best=float(np.nanmax(fs["L"][:nG])), J=int(s.sum()))
        lab = bank.labels[:nG]
        p_agree = None
        if "hole" in eh_freq and "elec" in eh_freq:
            p_agree = float(sum(eh_freq["hole"][i] * eh_freq["elec"][j] for i in range(nG) for j in range(nG)
                                if eh_freq["hole"][i] > 0 and eh_freq["elec"][j] > 0 and near(lab[i], lab[j])))
        eh["p_agree_bootstrap"] = p_agree
        # Task 1: the same cascade features from data (in the theory's energy frame) and from each theory
        Ef = np.round(np.arange(-40.0, 40.01, 0.25), 2)
        feats = dict(data=cascade_features(theory_frame_data(panel, info["shifts"], Ef), Ef, nu_fit),
                     ipt=cascade_features(theory_frame_model(bank.casc[ci], info["variant"], nu_fit, Ef), Ef, nu_fit))
        for k in ("qmc_unstrained", "qmc_strained"):
            kq = bank.names.index(k)
            feats[k] = cascade_features(theory_frame_model(bank.casc[kq], fit["info"][kq]["variant"], nu_fit, Ef), Ef, nu_fit)
        top = np.argsort(-p)[:5]
        res = dict(
            dataset=ds, panel=pn, label=label, J=J, seconds=None,
            names=bank.names, labels=bank.labels.tolist(), n_grid=nG, L=[float(x) for x in L],
            L_hole=eh_L.get("hole"), L_elec=eh_L.get("elec"),
            residual_corr_len=dict(data=tau_data, replicates=tau_rep),
            uncertainty="block bootstrap over fillings (2000 draws, blocks of 5 columns)",
            p_boot=[float(x) for x in p], qmc_bootstrap=qmc_boot,
            nu_nominal=panel["nu_nominal"].tolist(), nu_fit=nu_fit.tolist(), V=bank.V.tolist(),
            fit=dict(**dec, **summ, best=describe(bank, ci), variant=info["variant"], V_cnp=info["V_cnp"], dV=info["dV"],
                     c_nl=info["c_nl"], dE0=info["dE0"], gamma=info["gamma"]),
            top=[dict(**describe(bank, int(i)), p=float(p[i])) for i in top],
            L_ipt_best=float(L[ci]), L_qmc={k: float(L[bank.names.index(k)]) for k in ("qmc_unstrained", "qmc_strained")},
            qmc_fit={k: dict(variant=fit["info"][bank.names.index(k)]["variant"], dE0=fit["info"][bank.names.index(k)]["dE0"],
                             gamma=fit["info"][bank.names.index(k)]["gamma"]) for k in ("qmc_unstrained", "qmc_strained")},
            misfit=dict(data=mis.tolist(), null_lo=np.percentile(rep_mis, 2.5, 0).tolist(),
                        null_med=np.percentile(rep_mis, 50, 0).tolist(), null_hi=np.percentile(rep_mis, 97.5, 0).tolist(),
                        p=p_col.tolist(), frac_outside=float((mis > np.percentile(rep_mis, 97.5, 0)).mean()),
                        mean_rho=float(rho.mean()), mean_rho_null=float(np.sqrt(1 - rep_mis).mean())),
            global_test=dict(G_data=G_data, G_rep_median=float(np.median(G_rep)), p=p_global, n_rep=int(len(G_rep))),
            energy=dict(edges=EDGES.tolist(), **prof),
            eh=eh, features=feats,
            maps=dict(data=q8(M), theory=q8(Tc), resid=q8(resid, symmetric=True)),
            columns=dict(rows=[int(x) for x in info["rows"]], shifts=[float(x) for x in info["shifts"]], cascade=int(ci)),
            published=dict(theta=panel["panel_meta"].get("twist_angle_deg"),
                           heterostrain_percent=panel["panel_meta"].get("heterostrain_percent"),
                           site=panel["panel_meta"].get("site")),
        )
        res["seconds"] = round(time.time() - t0, 1)
        out.append(res)
        print(f"{ds}/{pn}: best {bank.names[ci]} boot freq {dec['p_map']:.3f} theta {dec['theta']:.3f}+-{summ['theta_sigma']:.3f} "
              f"| strained-IPT dL CI [{qmc_boot['qmc_strained']['lo']:+.1f},{qmc_boot['qmc_strained']['hi']:+.1f}] "
              f"P>0 {qmc_boot['qmc_strained']['p_better']:.3f} | e/h agree p {p_agree if p_agree is None else round(p_agree, 3)} "
              f"eps {dec['eps']:.2f} w {dec['w0w1']:.1f} | mean rho {rho.mean():.3f} (null {np.sqrt(1-rep_mis).mean():.3f}) "
              f"p_global {p_global:.3f} | hole {eh.get('hole', {}).get('best', {}).get('name')} elec {eh.get('elec', {}).get('best', {}).get('name')} | "
              f"dL qmc_u {res['L_qmc']['qmc_unstrained']-L[ci]:+.1f} qmc_s {res['L_qmc']['qmc_strained']-L[ci]:+.1f} | {res['seconds']}s",
              flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(temperature=T, emax=a.emax, highpass=a.highpass, n_rep=a.n_rep, panels=out)))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
