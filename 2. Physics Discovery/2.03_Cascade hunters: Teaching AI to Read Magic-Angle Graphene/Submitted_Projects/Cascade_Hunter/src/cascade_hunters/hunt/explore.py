"""Task 3: where do the real samples sit in parameter space? Same inversion engine, different statistics.

Differences from task 2 (pseudo-experiments):
  * real maps carry noise: the objective is chi^2 with a noise level estimated from the data (high-pass residual),
    per channel; the current is used when the panel has it, dI/dV otherwise (--channel);
  * instrument parameters get Gaussian priors Omega(eta) from the panel's meta.json (gate calibration read off the
    paper, temperature, lock-in amplitude), so that a good fit cannot hide behind impossible instrument settings;
  * the output is a table over all cascades (chi^2/dof, fitted instrument parameters, the prior penalty) and a
    residual map (V, nu) of the best fit, not a single label. A large residual is not by itself "missing physics":
    digitisation, the bias window and unmodelled instrument effects can cause it; read the map, not the number.
  * The twist angle measured by the authors (`twist_angle_deg`) is only compared with the fit afterwards.

    python -m cascade_hunters.hunt.explore wong2020 fig1c_low_res --out explore/wong_fig1c
    python -m cascade_hunters.hunt.explore oh2021 fig1c --channel didv --out explore/oh_fig1c

Check the IPT bias first (pinned windows narrower, resets earlier than QMC): run the same command on the QMC
reference cascades before reading eps off the IPT fit.
"""
import argparse, csv, json, re
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from ..io import theory_index, load_theory, load_experiment, gate_to_nu as nominal_nu
from .render import Operator
from .nuisance import KEYS, SCALE, LO, HI, CONT, STARTS, DV, to_params
from .objective import chi2_vector, misfit_columns
from . import gatemap
from .fit import GAMMA_STARTS

# Real data need wider bounds than the pseudo-experiments (nuisance.LO/HI cover the official generator only): with
# them, the Wong 2020 fit put sigma_E, V_mod, T and dE0 on their bounds and paid ~400 of prior penalty for a lock-in
# amplitude of 7.5 mV, because the measured peaks are much broader than the IPT ones. The unmodelled broadening
# (lifetime, disorder, strain) belongs in sigma_E and the filling smear, not in the measured T and lock-in.
LO_R, HI_R = LO.copy(), HI.copy()
LO_R[3], HI_R[3] = -10.0, 10.0          # dE0: +-10 meV
LO_R[4], HI_R[4] = -8.0, 8.0            # tip gating: +-8 meV per nu (the fit sat on -3 for Wong 2020)
LO_R[[5, 6, 7]], HI_R[[5, 6, 7]] = -10.0, 10.0   # transmission background kappa, c1, c2
HI_R[10] = 10.0                         # sigma_E up to 20 meV
HI_R[11] = 6.0                          # sigma_nu up to 0.3


def noise_level(y):
    """Robust noise estimate: MAD of the 4th difference along bias / sqrt(70) (white noise)."""
    d4 = np.diff(np.asarray(y, float), 4, axis=0)
    return float(1.4826 * np.median(np.abs(d4 - np.median(d4))) / np.sqrt(70.0))


def _num(x):
    if isinstance(x, (int, float)):
        return float(x)
    m = re.search(r"[-+]?\d+(\.\d+)?", str(x or ""))
    return float(m.group()) if m else None


def priors(panel_meta):
    """Gaussian priors (mean, sd) in physical units for the instrument parameters, from the panel meta."""
    cal = panel_meta.get("gate_to_filling") or {}
    pr = {}
    if "V_per_nu" in cal or ("V_g_nu_minus4" in cal and "V_g_nu_plus4" in cal):
        dv = cal.get("V_per_nu") or (cal["V_g_nu_plus4"] - cal["V_g_nu_minus4"]) / 8
        vc = cal.get("V_g_cnp", 0.5 * (cal.get("V_g_nu_plus4", 0) + cal.get("V_g_nu_minus4", 0)))
        pr["dV_per_nu"] = (float(dv), 0.05 * float(dv))       # reading accuracy about +-0.5 V over 8 units of nu
        pr["V_cnp"] = (float(vc), 0.5)
    T = _num(panel_meta.get("temperature_K"))
    if T is not None:
        pr["T_exp"] = (T, max(1.0, 0.3 * T))
    lk = panel_meta.get("lockin")
    vrms = _num(re.search(r"V_rms\s*=\s*([\d.]+)", str(lk or "")).group(1)) if lk and "V_rms" in str(lk) else None
    if vrms is not None:
        pr["V_mod"] = (vrms * np.sqrt(2), 0.3 * vrms)            # peak amplitude
    return pr


def _prior_residuals(q, pr):
    p = to_params(q); out = []
    for k, (m, s) in pr.items():
        out.append((p[k] - m) / s)
    return np.array(out)


def fit_real(op, y, gate, channel, sigma, pr, nfev=80, gamma_starts=True):
    """Gate map by table search (misfit), then least squares on chi^2 + priors; two broadening starts, and with
    gamma_starts also both from tip gating +-1.2 meV per nu (task 2: from gamma = 0 the fit can stall in a wrong
    (gamma, gate map) basin; the Wong 2020 meta notes tip-induced gating in the real data)."""
    best = None
    starts = dict(STARTS)
    if gamma_starts:
        starts.update({k: v for k, v in GAMMA_STARTS.items() if k.startswith("strong")})
    for q0 in starts.values():
        q = q0.copy()
        if "dV_per_nu" in pr:
            q[1] = (pr["dV_per_nu"][0] / DV - 1) / SCALE["dV"]
        if "V_cnp" in pr:
            q[0] = pr["V_cnp"][0] / SCALE["V_cnp"]
        grid = dict(V_cnp=q[0] * SCALE["V_cnp"] + np.arange(-2.0, 2.0001, 0.1),
                    lever=(1 + SCALE["dV"] * q[1]) * (1 + np.arange(-8.0, 8.0001, 0.5) / 100) - 1,
                    c_nl=np.arange(-0.16, 0.16001, 0.02))
        cands = gatemap.table_search(op, y, gate, q, grid=grid, keep=3, channel=channel)
        _, q = gatemap.refine(op, y, gate, q, cands, channel=channel)
        free = np.array(CONT)

        def f(x, q=q, free=free):
            qq = q.copy(); qq[free] = x
            m = op.render(to_params(qq), gate)[channel]
            return np.concatenate([chi2_vector(y, m, sigma), _prior_residuals(qq, pr)])

        # gate map also enters the priors: refit it jointly by a final small local refinement after LS
        r = least_squares(f, np.clip(q[free], LO_R[free], HI_R[free]), bounds=(LO_R[free], HI_R[free]), diff_step=1e-4,
                          max_nfev=nfev)
        q[free] = r.x
        chi = float((chi2_vector(y, op.render(to_params(q), gate)[channel], sigma) ** 2).sum())
        pen = float((_prior_residuals(q, pr) ** 2).sum())
        if best is None or chi + pen < best[0] + best[1]:
            best = (chi, pen, q)
    return best


GAP_LO, GAP_HI = np.array([0.0, 0.5]), np.array([0.95, 15.0])     # dip depth d, dip width w (meV)


def refit_gap(op, y, gate, channel, sigma, pr, q, nfev=80, starts=((0.3, 3.0), (0.5, 8.0))):
    """Refit the continuous instrument parameters together with a dip at E_F, A -> A [1 - d exp(-E^2/2 w^2)]
    (render.Operator._lb), from the no-dip solution q (same gate map). Returns (chi2, prior penalty, q, d, w)."""
    free = np.array(CONT)
    best = None
    for d0, w0 in starts:
        def f(x, q=q):
            qq = q.copy(); qq[free] = x[:-2]
            p = to_params(qq); p["gap_d"], p["gap_w"] = float(x[-2]), float(x[-1])
            return np.concatenate([chi2_vector(y, op.render(p, gate)[channel], sigma), _prior_residuals(qq, pr)])
        x0 = np.r_[np.clip(q[free], LO_R[free], HI_R[free]), d0, w0]
        r = least_squares(f, x0, bounds=(np.r_[LO_R[free], GAP_LO], np.r_[HI_R[free], GAP_HI]), diff_step=1e-4,
                          max_nfev=nfev)
        qq = q.copy(); qq[free] = r.x[:-2]
        res = f(r.x)
        n = len(res) - len(pr)
        chi, pen = float((res[:n] ** 2).sum()), float((res[n:] ** 2).sum())
        if best is None or chi + pen < best[0] + best[1]:
            best = (chi, pen, qq, float(r.x[-2]), float(r.x[-1]))
    return best


def load_candidate(name):
    """A theory cascade by name: an IPT node of the index, 'qmc' (the CT-QMC reference) or a tbg-ipt run folder."""
    if name == "qmc" or Path(name).is_dir():
        from .task3 import load_source
        return load_source(name)
    return load_theory(name)


def _fit_one(job):
    name, bias, y, gate, channel, sigma, pr = job
    op = Operator(load_candidate(name), bias=bias)
    chi, pen, q = fit_real(op, y, gate, channel, sigma, pr)
    mis = float(misfit_columns(y, op.render(to_params(q), gate)[channel]).mean())
    return chi, pen, q, mis


def _gap_one(job):
    name, bias, y, gate, channel, sigma, pr, q = job
    op = Operator(load_candidate(name), bias=bias)
    return refit_gap(op, y, gate, channel, sigma, pr, np.asarray(q, float))


def load_panel(dataset, panel):
    """An official panel (load_experiment) or a local dataset folder with <panel>.npz and meta.json in the same
    format (scripts/fetch_oh_deviceB.py)."""
    d = Path(dataset)
    if d.is_dir():
        r = np.load(d / f"{panel}.npz")
        out = {k: r[k] for k in r.files}
        out["meta"] = json.loads((d / "meta.json").read_text())
        out["panel_meta"] = out["meta"].get("panels", {}).get(panel, {})
        return out
    return load_experiment(dataset, panel)


def inputs(dataset, panel, channel=None, nu_window=3.9, emax=None, nu_range=None):
    """The data as fitted: (bias, gate, y, channel, sigma, priors, panel meta). nu_range (lo, hi): keep only the
    columns with nominal nu in [lo, hi] (hole side and electron side fitted separately)."""
    ex = load_panel(dataset, panel)
    pm = ex["panel_meta"]
    bias, gate = np.asarray(ex["bias"], float), np.asarray(ex["gate"], float)
    channel = channel or ("current" if "current" in ex else "didv")
    y = np.asarray(ex[channel], float)
    if y.shape != (len(bias), len(gate)):
        raise ValueError(f"{dataset}/{panel}: {channel} has shape {y.shape}, expected (n_bias, n_gate)")
    if nu_window is not None and (pm.get("gate_to_filling") or {}):
        nn = nominal_nu(gate, pm)
        keep = np.abs(nn) <= nu_window
        if nu_range is not None:
            keep &= (nn >= nu_range[0]) & (nn <= nu_range[1])
        gate, y = gate[keep], y[:, keep]
    if emax is not None:
        rows = np.abs(bias) <= emax
        bias, y = bias[rows], y[rows]
    return bias, gate, y, channel, noise_level(y), priors(pm), pm


def run(dataset, panel, channel=None, out=None, names=None, workers=1, nu_window=3.9, emax=None, extra=(),
        gap_top=0, nu_range=None):
    """nu_window: keep only the gate columns with |nu| <= nu_window under the panel's nominal calibration. The
    theory covers the flat bands (|nu| <= 4) only; beyond, the remote bands are the brightest features of the maps
    and, kept, they drag the gate map and the broadening (Wong 2020 fig. 1c spans nu = -5.4..5.2).
    emax: keep only |bias| <= emax mV (None: all). extra: candidates beyond the IPT grid ('qmc', tbg-ipt run
    folders), fitted the same way and listed with theta = eps = w0w1 = None. gap_top: then run `analyse`."""
    bias, gate, y, channel, sigma, pr, pm = inputs(dataset, panel, channel, nu_window, emax, nu_range)
    idx = [r for r in theory_index() if names is None or r["name"] in names]
    idx += [dict(name=str(e), theta=None, eps=None, w0w1=None) for e in extra]
    jobs = [(r["name"], bias, y, gate, channel, sigma, pr) for r in idx]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            fits = pool.map(_fit_one, jobs, chunksize=1)
    else:
        fits = [_fit_one(j) for j in jobs]
    rows, best, saved = [], None, {}
    dof = y.size - len(KEYS)
    for r, (chi, pen, q, mis) in zip(idx, fits):
        saved[r["name"]] = dict(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], chi2=chi, prior_penalty=pen,
                                misfit_col=mis, q=[float(v) for v in q])
        rows.append(dict(cascade=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], chi2_dof=chi / dof,
                         prior_penalty=pen, misfit_col=mis, **{k: v for k, v in to_params(q).items() if k in
                                               ("V_cnp", "dV_per_nu", "c_nl", "dE0", "gamma_tip", "T_exp", "V_mod",
                                                "sigma_E", "sigma_nu", "r_cf", "kappa")}))
        if r["theta"] is None:
            continue                                   # extra candidates are compared, not ranked with the grid
        if best is None or chi + pen < best[0]:
            best = (chi + pen, r["name"], q, None)
        print(f"{r['name']}: chi2/dof {chi / dof:.3f}  prior {pen:.1f}  misfit/col {mis:.2e}", flush=True)
    best = best[:3] + (Operator(load_theory(best[1]), bias=bias),)
    extra_rows = [r for r in rows if r["theta"] is None]
    rows = [r for r in rows if r["theta"] is not None]
    rows.sort(key=lambda r: r["chi2_dof"] * (y.size - len(KEYS)) + r["prior_penalty"])
    res = dict(dataset=dataset, panel=panel, channel=channel, noise_sigma=sigma, priors=pr, nu_window=nu_window,
               emax=emax, n_cols=int(len(gate)), n_bias=int(len(bias)),
               measured_twist_deg=pm.get("twist_angle_deg"), best=rows[0], top5=rows[:5], extra=extra_rows)
    if out:
        o = Path(out); o.mkdir(parents=True, exist_ok=True)
        with open(o / "cascades.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        _, name, q, op = best
        m = op.render(to_params(q), gate)
        mm = m[channel]
        a = (y * mm).sum(0) / np.maximum((mm * mm).sum(0), 1e-30)
        np.savez_compressed(o / "best_fit.npz", bias=bias, gate=gate, nu=m["nu"], data=y, model=a * mm,
                            residual=y - a * mm, misfit_per_column=misfit_columns(y, mm))
        (o / "summary.json").write_text(json.dumps(res, indent=1, default=float))
        (o / "fits.json").write_text(json.dumps(dict(dataset=dataset, panel=panel, channel=channel, nu_window=nu_window,
                                                     emax=emax, nu_range=nu_range, dof=dof, fits=saved), indent=0))
        _plot(o / "best_fit.png", bias, m["nu"], y, a * mm, name, channel)
        if gap_top:
            res["analysis"] = analyse(o, gap_top=gap_top, workers=workers)
    return res


# Regions of the (bias, nu) map for the attribution of chi^2 differences: they follow the cascade signatures.
NEAR_INT = 0.2                     # |nu - round(nu)| < NEAR_INT: the resets; the rest: the plateau interiors
E_BANDS = ((0.0, 10.0), (10.0, 30.0), (30.0, np.inf))   # near E_F (pinned peak) / branches / remote tails


def _resid2(op, q, y, gate, channel, sigma, gap=None):
    p = to_params(np.asarray(q, float))
    if gap is not None:
        p["gap_d"], p["gap_w"] = gap
    m = op.render(p, gate)
    return chi2_vector(y, m[channel], sigma).reshape(y.shape) ** 2, m


def attribution(r1, rk, bias, nu):
    """Split chi^2(k) - chi^2(best) over (column region) x (energy band); fractions of the total difference."""
    d = rk - r1
    tot = float(d.sum())
    col = np.abs(nu - np.round(nu)) < NEAR_INT
    out = dict(delta_chi2=tot, regions={})
    for cname, cm in (("near_integer", col), ("plateau", ~col)):
        for lo, hi in E_BANDS:
            em = (np.abs(bias) >= lo) & (np.abs(bias) < hi)
            if not em.any():
                continue
            v = float(d[np.ix_(em, cm)].sum())
            out["regions"][f"{cname}|E|{lo:g}-{hi:g}"] = dict(delta=v, fraction=v / tot if tot else None)
    return out


def _nu_bands(nu, width=0.5):
    lo = np.floor(nu.min() / width) * width
    return [(a, a + width) for a in np.arange(lo, nu.max(), width) if ((nu >= a) & (nu < a + width)).sum() >= 2]


def analyse(o, gap_top=10, top=5, workers=1, d_grid=np.round(np.arange(0.0, 0.951, 0.05), 3),
            w_grid=(2.0, 4.0, 8.0, 12.0)):
    """From a finished run (fits.json), without refitting the grid:
      * attribution: where the chi^2 gap between the best cascade and each of the next top-1 comes from;
      * dip at E_F: refit of the gap_top best cascades with the dip parameters (d, w), chi^2 and ranks with and
        without, and a profile d(nu) in bands of nu for the best cascade with dip (w and instrument fixed);
      * models.npz: data and model maps (best `top` cascades, and the best with dip) on the fitted nu, for the
        data-space signatures (signatures.py)."""
    o = Path(o)
    fj = json.loads((o / "fits.json").read_text())
    bias, gate, y, channel, sigma, pr, pm = inputs(fj["dataset"], fj["panel"], fj["channel"], fj["nu_window"],
                                                   fj["emax"], fj.get("nu_range"))
    fits = fj["fits"]
    grid = sorted((n for n in fits if fits[n]["theta"] is not None),
                  key=lambda n: fits[n]["chi2"] + fits[n]["prior_penalty"])
    dof = fj["dof"]
    names = grid[:max(top, 1)]
    ops = {n: Operator(load_candidate(n), bias=bias) for n in names}
    r_best, m_best = _resid2(ops[names[0]], fits[names[0]]["q"], y, gate, channel, sigma)
    nu = m_best["nu"]
    att = []
    for n in names[1:]:
        rk, _ = _resid2(ops[n], fits[n]["q"], y, gate, channel, sigma)
        a = attribution(r_best, rk, bias, nu)
        a.update(best=names[0], other=n, delta_prior=fits[n]["prior_penalty"] - fits[names[0]]["prior_penalty"])
        att.append(a)
    models = {}
    for n in names:
        _, m = _resid2(ops[n], fits[n]["q"], y, gate, channel, sigma)
        mm = m[channel]
        a = (y * mm).sum(0) / np.maximum((mm * mm).sum(0), 1e-30)
        models[n] = (a * mm, m["nu"])
    res = dict(attribution=att, near_integer=NEAR_INT, energy_bands=[list(b) for b in E_BANDS])
    if gap_top:
        cand = grid[:gap_top] + [n for n in fits if fits[n]["theta"] is None]
        jobs = [(n, bias, y, gate, channel, sigma, pr, fits[n]["q"]) for n in cand]
        if workers > 1:
            from multiprocessing import Pool
            with Pool(min(workers, len(jobs))) as pool:
                gfits = pool.map(_gap_one, jobs, chunksize=1)
        else:
            gfits = [_gap_one(j) for j in jobs]
        rows = []
        for n, (chi, pen, q, d, w) in zip(cand, gfits):
            f0 = fits[n]
            rows.append(dict(cascade=n, theta=f0["theta"], eps=f0["eps"], w0w1=f0["w0w1"],
                             chi2_dof=f0["chi2"] / dof, chi2_dof_gap=chi / (dof - 2), prior=f0["prior_penalty"],
                             prior_gap=pen, gap_d=d, gap_w=w,
                             delta_chi2=f0["chi2"] + f0["prior_penalty"] - chi - pen, q_gap=[float(v) for v in q]))
            print(f"{n}: chi2/dof {f0['chi2'] / dof:.3f} -> with dip {chi / (dof - 2):.3f}  (d {d:.2f}, w {w:.1f} meV)",
                  flush=True)
        gr = [r for r in rows if r["theta"] is not None]
        for key, rk in (("chi2_dof", "rank_no_gap"), ("chi2_dof_gap", "rank_gap")):
            for i, r in enumerate(sorted(gr, key=lambda r: r[key] * dof + (r["prior"] if key == "chi2_dof" else
                                                                           r["prior_gap"]))):
                r[rk] = i
        bg = min(gr, key=lambda r: r["chi2_dof_gap"] * (dof - 2) + r["prior_gap"])
        # BIC difference for 2 extra parameters (chi^2 is -2 log L up to a constant)
        bic = bg["delta_chi2"] - 2 * np.log(y.size)
        # d(nu) profile. A single dip at every nu is the wrong test when the dip comes and goes with the filling
        # (Wong 2020: a peak at E_F on the hole side, a dip on the electron side), so: the best cascade without
        # dip, its instrument fixed, and (d, w) free per band of nu. Errors are rescaled by chi^2/dof of the band
        # (the model error dominates the noise: chi^2/dof ~ 10^3 on the real maps), delta chi^2 <= chi^2/dof.
        op = ops[names[0]]
        q0 = np.asarray(fits[names[0]]["q"], float)
        R = {}
        for w in w_grid:
            for d in d_grid:
                r2, m = _resid2(op, q0, y, gate, channel, sigma, gap=(float(d), float(w)) if d > 0 else None)
                R[(float(d), float(w))] = r2.sum(0)
        nu_g = m["nu"]
        prof = []
        for lo, hi in _nu_bands(nu_g):
            c = (nu_g >= lo) & (nu_g < hi)
            chi = {k: float(v[c].sum()) for k, v in R.items()}
            k = min(chi, key=chi.get)
            c0 = chi[(0.0, float(w_grid[0]))]
            scale = max(chi[k] / (c.sum() * len(bias)), 1.0)
            ok = [kk[0] for kk, v in chi.items() if v <= chi[k] + scale]
            prof.append(dict(nu_lo=float(lo), nu_hi=float(hi), n_cols=int(c.sum()), d=k[0], w=k[1],
                             d_lo=float(min(ok)), d_hi=float(max(ok)), delta_chi2_vs_no_dip=c0 - chi[k],
                             significance=(c0 - chi[k]) / scale))
        qg = np.asarray(bg["q_gap"], float)
        op = Operator(load_candidate(bg["cascade"]), bias=bias)
        r2, m = _resid2(op, qg, y, gate, channel, sigma, gap=(bg["gap_d"], bg["gap_w"]))
        mm = m[channel]
        a = (y * mm).sum(0) / np.maximum((mm * mm).sum(0), 1e-30)
        models[f"{bg['cascade']}+dip"] = (a * mm, m["nu"])
        res["gap"] = dict(rows=rows, best=bg["cascade"], best_d=bg["gap_d"], best_w=bg["gap_w"],
                          delta_chi2=bg["delta_chi2"], delta_bic=float(bic),
                          best_no_gap=grid[0], ranking_changed=bg["cascade"] != grid[0],
                          profile_cascade=names[0], profile=prof)
    np.savez_compressed(o / "models.npz", bias=bias, nu=nu, data=y, names=np.array(list(models)),
                        **{f"model_{i}": v[0] for i, v in enumerate(models.values())},
                        **{f"nu_{i}": v[1] for i, v in enumerate(models.values())})
    (o / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    return res



def _plot(path, bias, nu, y, m, name, channel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    ext = [bias[0], bias[-1], nu[0], nu[-1]]
    v = np.percentile(np.abs(y), 99)
    for a, z, t in zip(ax, (y, m, y - m), ("data", f"best fit: {name}", "residual")):
        im = a.imshow(z.T, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r" if t == "residual" else "magma",
                      vmin=-v / 4 if t == "residual" else None, vmax=v / 4 if t == "residual" else v)
        a.set_title(t); a.set_xlabel("bias (mV)")
        fig.colorbar(im, ax=a)
    ax[0].set_ylabel("filling nu (fitted gate map)")
    fig.suptitle(f"{channel}"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset"); ap.add_argument("panel")
    ap.add_argument("--channel", choices=["current", "didv"], default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--nu_window", type=float, default=3.9)
    ap.add_argument("--emax", type=float, default=None)
    ap.add_argument("--extra", nargs="*", default=[], help="candidates beyond the grid: qmc, tbg-ipt run folders")
    ap.add_argument("--gap_top", type=int, default=0, help="then refit the N best cascades with a dip at E_F")
    ap.add_argument("--analyse_only", action="store_true", help="only the analysis of a finished run (--out)")
    ap.add_argument("--names", nargs="*", default=None, help="restrict the grid (tests)")
    ap.add_argument("--nu_range", nargs=2, type=float, default=None, help="fit only nominal nu in [lo, hi]")
    a = ap.parse_args(argv)
    out = a.out or f"explore/{Path(a.dataset).name}_{a.panel}"
    if a.analyse_only:
        res = analyse(out, gap_top=a.gap_top, workers=a.workers)
        print(json.dumps({k: v for k, v in res.get("gap", {}).items() if k != "rows"}, indent=1, default=float))
        return
    res = run(a.dataset, a.panel, a.channel, out, names=a.names, workers=a.workers, nu_window=a.nu_window,
              emax=a.emax, extra=a.extra, gap_top=a.gap_top, nu_range=a.nu_range)
    print(json.dumps(dict(best=res["best"], measured_twist_deg=res["measured_twist_deg"]), indent=1, default=float))


if __name__ == "__main__":
    main()
