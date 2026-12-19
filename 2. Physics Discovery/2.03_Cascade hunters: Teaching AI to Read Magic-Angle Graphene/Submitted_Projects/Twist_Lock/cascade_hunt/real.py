"""Tasks 1 and 3: place the real STM cascades in (theta, eps, w0/w1) and compare features with theory.

Blind fit: the panel's own gate calibration is only the centre of a wide search (offset +-0.15 nu, lever arm +-8 %,
quadratic term), with a free bias offset (+-3 meV) and tip gating (+-2 meV per unit nu). The authors' twist angle is
read only after the fit, for the comparison.

    python -m cascade_hunt.real            # writes results/task3/*.csv, *.json and figures
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import cascade_hunters as ch
from functools import partial
from .matcher import Matcher, Theory, prep, prep_highpass, gate_to_nu, nearest_row, SMOOTH

PANELS = [  # dataset, panel, column subsampling (to ~0.05 nu per column), site
    ("wong2020", "fig1c_low_res", 1, "AA"),
    ("oh2021", "fig1c", 3, "AA"),
    ("choi2021natphys", "fig4a", 3, "AB"),
]
NU_LIM = 3.6          # use the flat-band columns only (nominal |nu| <= 3.6)


def calibration(panel_meta):
    cal = panel_meta["gate_to_filling"]
    V0 = 0.5 * (cal["V_g_nu_minus4"] + cal["V_g_nu_plus4"])
    dV0 = (cal["V_g_nu_plus4"] - cal["V_g_nu_minus4"]) / 8.0
    return V0, dV0


def load_panel(ds, panel, step=1, nu_lim=NU_LIM, side=None):
    e = ch.load_experiment(ds, panel)
    V0, dV0 = calibration(e["panel_meta"])
    gate, bias, didv = np.asarray(e["gate"], float), np.asarray(e["bias"], float), np.asarray(e["didv"], float)
    nu = (gate - V0) / dV0
    keep = np.abs(nu) <= nu_lim
    if side == "holes":
        keep &= nu < 0
    elif side == "electrons":
        keep &= nu > 0
    idx = np.where(keep)[0][::step]
    return dict(bias=bias, gate=gate[idx], didv=didv[:, idx], V0=V0, dV0=dV0, meta=e["panel_meta"],
                emax=min(60.0, float(np.max(np.abs(bias))) - 1.0))


def real_hypotheses(V0, dV0):
    off = np.round(np.arange(-0.15, 0.1501, 0.025), 4)          # in units of nu
    rel = np.round(np.arange(-0.08, 0.0801, 0.01), 4)
    cnl = np.round(np.arange(-0.015, 0.01501, 0.003), 4)         # V per nu^2, in units of the lever arm
    G = np.array([(V0 + o * dV0, dV0 * (1 + r), c * dV0) for o in off for r in rel for c in cnl])
    dE0 = np.arange(-5.0, 5.001, 0.5)
    gam = np.arange(-3.0, 3.001, 0.25)
    S = np.array([(a, b) for a in dE0 for b in gam])
    return (G, np.ones(len(G), np.int32), S, np.ones(len(S), np.int32)), 5.0 + 3.0 * 4.0


HIGHPASS = 10.0      # meV: slow background removed from data and theory alike (prep_highpass)
SMOOTHS = (1.5, 3.0, 5.0)   # meV: theory broadening scanned for real data (the data are smoothed by 1.5 meV)


def fit(M, d, names=None):
    hyps, smax = real_hypotheses(d["V0"], d["dV0"])
    return M.match(d["didv"], d["bias"], d["gate"], hyps=hyps, smax=smax, emax=d["emax"], names=names,
                   prep_fn=partial(prep_highpass, highpass=HIGHPASS))


def fit_exact_axes(M, d):
    hyps = (np.array([[d["V0"], d["dV0"], 0.0]]), np.ones(1, np.int32), np.array([[0.0, 0.0]]), np.ones(1, np.int32))
    return M.match(d["didv"], d["bias"], d["gate"], hyps=hyps, smax=0.5, emax=d["emax"],
                   prep_fn=partial(prep_highpass, highpass=HIGHPASS))


def summary(sc, label, k=5):
    order = sorted(sc, key=lambda n: -sc[n]["score"])
    top = [dict(cascade=n, theta=label[n]["theta"], eps=label[n]["eps"], w0w1=label[n]["w0w1"],
                corr=round(sc[n]["score"], 4), gate=[round(x, 3) for x in sc[n]["gate"]],
                shift=[round(x, 3) for x in sc[n]["shift"]]) for n in order[:k]]
    return top


def bootstrap(M, d, names, label, n_boot=40, block_nu=0.3, seed=0):
    """Block bootstrap over gate columns (blocks of ~block_nu in filling), refitting the top candidates."""
    rng = np.random.default_rng(seed)
    nu = (d["gate"] - d["V0"]) / d["dV0"]
    edges = np.arange(nu.min(), nu.max() + block_nu, block_nu)
    blocks = [np.where((nu >= a) & (nu < a + block_nu))[0] for a in edges]
    blocks = [b for b in blocks if len(b)]
    picks = []
    for _ in range(n_boot):
        sel = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        sel = np.sort(sel)
        dd = dict(d, gate=d["gate"][sel], didv=d["didv"][:, sel])
        sc = fit(M, dd, names)
        b = max(sc, key=lambda n: sc[n]["score"])
        picks.append((label[b]["theta"], label[b]["eps"], label[b]["w0w1"]))
    P = np.array(picks)
    return dict(theta_mean=float(P[:, 0].mean()), theta_sd=float(P[:, 0].std()), eps_mean=float(P[:, 1].mean()),
                eps_sd=float(P[:, 1].std()), w0w1_counts={str(w): int((P[:, 2] == w).sum()) for w in (0.7, 0.8, 0.9)},
                picks=P.tolist())


# ----------------------------------------------------------------------------- QMC reference
def load_qmc(folder="cascade_plot_2"):
    """CT-QMC A(w, nu) of the THF model (T = 11.6 K, no strain): returns w (meV), nu, A (n_nu, n_w)."""
    raw = np.loadtxt(ch.data_dir() / "theory/qmc" / folder / "aw_tot.dat")
    occ, w, a = raw[:, 0], raw[:, 1], raw[:, 2]
    nus = np.unique(np.round(occ - 12.0, 4))
    ws = np.unique(np.round(w, 4))
    A = np.full((len(nus), len(ws)), np.nan)
    iu = np.searchsorted(nus, np.round(occ - 12.0, 4)); iw = np.searchsorted(ws, np.round(w, 4))
    A[iu, iw] = a
    good = ~np.isnan(A).any(1)
    return ws, nus[good], A[good]


def qmc_as_map(gate_step=1.0, dV=9.5, nu_lim=NU_LIM):
    """The QMC cascade on an STM-like grid (bias of Wong 2020, nominal gate map, no instrument effects)."""
    w, nus, A = load_qmc()
    bias = np.linspace(-75.0, 74.6, 188)
    gate = np.arange(-nu_lim * dV, nu_lim * dV + 1e-9, gate_step)
    nu = gate / dV
    rows = np.array([A[np.argmin(np.abs(nus - n))] for n in nu])
    didv = np.array([np.interp(bias, w, r) for r in rows]).T
    return dict(bias=bias, gate=gate, didv=didv, V0=0.0, dV0=dV, emax=60.0)


# ----------------------------------------------------------------------------- features
def ridge(M, E, emax=40.0):
    sel = np.abs(E) <= emax
    return E[sel][np.argmax(M[sel], axis=0)]


def interval_features(nu, r, pin_tol=4.0):
    """Per integer interval (n, n+1): the pinned window (where the spectral peak sits within pin_tol meV of E_F):
    its start, end (the reset: where the peak leaves E_F) and width in filling, and the branch energy (the peak
    energy just after the reset)."""
    out = []
    for n in range(int(np.floor(nu.min())), int(np.ceil(nu.max()))):
        m = (nu > n) & (nu < n + 1)
        if m.sum() < 5:
            continue
        rr, nn = r[m], nu[m]
        pin = np.abs(rr) <= pin_tol
        row = dict(interval=f"{n}..{n + 1}", pinned_fraction=round(float(pin.mean()), 3), pin_start=None, pin_end=None,
                   branch_energy_meV=None)
        if pin.any():
            # longest contiguous pinned run
            runs, start = [], None
            for k, v in enumerate(pin):
                if v and start is None:
                    start = k
                if (not v or k == len(pin) - 1) and start is not None:
                    end = k if v else k - 1
                    runs.append((start, end)); start = None
            a, b = max(runs, key=lambda t: t[1] - t[0])
            row.update(pin_start=round(float(nn[a]), 3), pin_end=round(float(nn[b]), 3),
                       branch_energy_meV=round(float(rr[b + 1]), 1) if b + 1 < len(rr) else None)
        out.append(row)
    return out


def maps_for_features(d, th, best):
    """Prepped data columns on the fitted filling axis, and the best IPT cascade on the same axis (same shifts)."""
    X, Vw = prep_highpass(d["didv"], d["bias"], d["emax"], HIGHPASS)
    g, s = best["gate"], best["shift"]
    nu = gate_to_nu(d["gate"], *g)
    c = th.c[best["cascade"]]
    I = nearest_row(c["nu"], nu)
    xg = c["w0"] + c["dw"] * np.arange(c["A"].shape[1])
    Y = np.array([np.interp(Vw - (s[0] + s[1] * c["nu"][i]), xg, c["A"][i]) for i in I]).T
    Y = Y / Y.mean(0, keepdims=True)
    o = np.argsort(nu)
    return nu[o], Vw, X[:, o], Y[:, o]


def main(out="results/task3", n_boot=30, only=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    report = {}
    t0 = time.time()
    models = {sm: Matcher(Theory(smooth=sm, highpass=HIGHPASS, emax=60.0), strict_range=False) for sm in SMOOTHS}
    label = models[SMOOTHS[0]].th.label
    jobs = [("qmc", "cascade_plot_2", 1, "theory")] + PANELS
    for ds, panel, step, site in jobs:
        if only and ds not in only:
            continue
        d = qmc_as_map() if ds == "qmc" else load_panel(ds, panel, step)
        scan = {}
        for sm, M in models.items():
            sc = fit(M, d)
            scan[sm] = dict(sc=sc, best=max(v["score"] for v in sc.values()))
        sm_best = max(scan, key=lambda k: scan[k]["best"])
        M, sc = models[sm_best], scan[sm_best]["sc"]
        top = summary(sc, label, k=10)
        rep = dict(site=site, n_columns=int(d["gate"].size), theory_smoothing_meV=sm_best,
                   smoothing_scan={str(k): summary(v["sc"], label, k=3) for k, v in scan.items()}, top=top,
                   landscape=[dict(cascade=n, theta=label[n]["theta"], eps=label[n]["eps"], w0w1=label[n]["w0w1"],
                                   corr=round(sc[n]["score"], 5)) for n in M.th.names],
                   nominal_calibration=dict(V_cnp=round(d["V0"], 3), dV_per_nu=round(d["dV0"], 4)))
        if ds == "qmc":
            ex = {str(k): summary(fit_exact_axes(Mk, d), label, k=5) for k, Mk in models.items()}
            rep["exact_axes"] = ex
            rep["assumed_parameters"] = "theta 1.05 deg, eps 6 (U = 57.95 meV), xi = 10 nm, w0/w1 0.8 (Rai, Crippa et al. PRX 2024)"
            for name in ("th1.06_xi10_eps6", "th1.04_xi10_eps6"):
                dd = dict(cascade=name, gate=(0.0, 9.5, 0.0), shift=(0.0, 0.0))
                nu, Vw, X, Y = maps_for_features(d, models[1.5].th, dd)
                rep[f"features_vs_{name}"] = dict(qmc=interval_features(nu, ridge(X, Vw)), ipt=interval_features(nu, ridge(Y, Vw)))
                np.savez_compressed(out / f"maps_qmc_vs_{name}.npz", nu=nu, bias=Vw, data=X, ipt=Y)
        else:
            halves = {side: summary(fit(M, load_panel(ds, panel, step, side=side)), label, k=3)
                      for side in ("holes", "electrons")}
            rep["halves"] = halves
            rep["bootstrap"] = bootstrap(M, d, [t["cascade"] for t in top], label, n_boot=n_boot)
            rep["twist_angle_measured"] = d["meta"].get("twist_angle_deg")
        nu, Vw, X, Y = maps_for_features(d, M.th, top[0])
        rep["features"] = dict(data=interval_features(nu, ridge(X, Vw)), ipt_best=interval_features(nu, ridge(Y, Vw)))
        np.savez_compressed(out / f"maps_{ds}_{panel}.npz", nu=nu, bias=Vw, data=X, ipt=Y)
        report[f"{ds}/{panel}"] = rep
        (out / f"task3_{ds}.json").write_text(json.dumps(rep, indent=1))
        print(ds, panel, "smooth", sm_best, "top", top[0]["cascade"], top[0]["corr"], round(time.time() - t0), "s",
              file=sys.stderr)
    return report


if __name__ == "__main__":
    main(only=sys.argv[1:] or None)
