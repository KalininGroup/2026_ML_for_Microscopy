"""Task 3, the tunnelling maps of the other samples of the kit, with the analysis of t3.py unchanged (same axes, windows, normalisation, features and error budget).
Zhang 2026 (planar tunnelling) and Xiao 2026 (quantum twisting microscope) give the filling of every pixel, because the bias also gates the sample: the map is read along lines of
constant filling. Hu 2025 and Yu 2022 measured compressibility, not tunnelling: see t3_mu.py. python t3_more.py -> results/t3_more.json, printed table"""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
import cascade_hunters as ch
import t3

# Strain in %, from the papers (opened): Xiao 0.03 +- 0.02 (0.02-0.06 over the spots), Wong device A 0.1, device B 0.2, Oh 0.4. Zhang: 0.1 is a model setting matched to the entropy, not a measurement.
SAMPLES = [("Xiao, flat-band momentum", "xiao2026", "fig4a", .03, "AA-like"), ("Xiao, Gamma point", "xiao2026", "fig4b", .03, "Gamma"), ("Zhang, planar", "zhang2026", "fig1b", None, "average"),
           ("Wong, AA site", "wong2020", "fig1c_low_res", .1, "AA"), ("Oh, AA site", "oh2021", "fig1c", .4, "AA"), ("Wong device B, AB site", "wong2020", "fig3a", .2, "AB"), ("Choi, AB site", "choi2021natphys", "fig4a", None, "AB")]


def sheared_view(ds, pan, nu=t3.NU, e=t3.E, dnu=0.):
    """t3.real_view for a map whose filling changes with bias (nu_2d): bias bins of 1 mV, then linear interpolation in filling, row by row. The centre of the energy axis is linear between bias steps of 2 mV."""
    x = ch.load_experiment(ds, pan); D, V, G = x["didv"].astype(float), x["bias"], x["nu_2d"] + dnu
    R = np.array([np.interp(nu, g[np.argsort(g)], d[np.argsort(g)], left=np.nan, right=np.nan) for g, d in zip(G, D)])
    return np.array([np.interp(e, V, c, left=np.nan, right=np.nan) for c in R.T]).T


def view(ds, pan, **k): return (sheared_view if "nu_2d" in ch.load_experiment(ds, pan) else t3.real_view)(ds, pan, **k)


def measure(ds, pan, side):
    """t3.real_features with the right view: same analysis choices, same +-0.05 in filling."""
    return t3.with_error([(view(ds, pan), z) for z in t3.ZW] + [(view(ds, pan, dnu=d), {}) for d in (-.05, .05)], side=side)


def qmc_momentum(point):
    """QMC with 0.15 % strain at one momentum ('K': flat bands, 'G': Gamma), what a momentum-resolved probe sees -> TheoryCascade."""
    a = np.loadtxt(next((t3.data_dir() / "theory/qmc/cascade_plot_4").glob(f"*_{point}*"))); occ, i = np.unique(a[:, 0], return_inverse=True); w = np.unique(a[:, 1])
    A = np.zeros((len(occ), len(w))); A[i, np.searchsorted(w, a[:, 1])] = a[:, 2]; g = t3.NU; W = np.arange(-250., 250.01, .25)
    A = np.array([np.interp(W, w, A[abs(occ - 12 - n).argmin()]) for n in g]); return t3.TheoryCascade(W, g, A, 0 * A, {})


def neutrality_and_one(M, side):
    """Depth of the zero-bias minimum at neutrality (against the highest signal up to filling 2.4) and at filling 1 (as in t3.features)."""
    z = np.nanmean(t3.norm(M)[abs(t3.E) <= 4], 0)[::side]; ok = np.isfinite(z); nu = np.linspace(-.2, 2.4, 261); z = np.interp(nu, t3.NU[ok], gaussian_filter1d(z[ok], .35))
    low = [np.argmin(np.where(abs(nu - n) <= .45, z, np.inf)) for n in (0, 1)]; return [float((t - z[i]) / (t + z[i])) for t, i in zip((z.max(), z[low[0]:low[1] + 1].max()), low)]


def instrument_scan(c, T, side, target=.15):
    """Energy blur (0-15 meV, standard deviation) and filling spread (0-0.5), the same at all fillings: the deepest neutrality that remains once the dip at filling 1 is as shallow as target."""
    best = (0., None)
    for b in (.5, 2, 4, 6, 8, 10, 12, 15):
        M = t3.view(c, blur=(T, 1.4, b))
        for s in np.arange(0, .51, .05):
            n, one = neutrality_and_one(gaussian_filter1d(M, s / .1, axis=1) if s else M, side)
            if one <= target: best = max(best, (n, (b, float(s))), key=lambda q: q[0])
    return best


def twist_scan(c, T, side, target=.15):
    """Filling spread that grows with filling, as a spread of the twist angle gives (zero at neutrality): smallest spread per electron that makes filling 1 as shallow as target, and the depths at 1, 2, 3 then."""
    k = [t3.NAMES.index(f"contrast{i}") for i in (0, 1, 2)]; M = t3.view(c, blur=(T, 1.4, 1.)); ok = np.isfinite(M).all(0); nu = t3.NU[ok]
    for a in np.arange(.02, .8, .02):
        W = np.exp(-.5 * ((nu[:, None] - nu[None]) / np.maximum(a * abs(nu[None]), .02)) ** 2); d = t3.features(M[:, ok] @ (W / W.sum(0)), nu=nu, side=side)[k]
        if d[0] <= target: return dict(spread_per_electron=float(a), depths=d.tolist())


def blind_fit():
    """The fit of t3_features.py, unchanged, for the flat-band map of Xiao: best of the 86 cascades per group of features, solver bias as systematic error."""
    import t3_features as F
    IX = t3.theory_index(); TF = [t3.theory_features(t3.load_theory(r["name"])) for r in IX]; T, sT = np.array([q[0] for q in TF]), np.array([q[1] for q in TF]); bias = np.array(json.load(open(t3.OUT / "t3_features.json"))["bias"]); out = {}
    for s, t in ((1, "electrons"), (-1, "holes")):
        x, e, _ = measure("xiao2026", "fig4a", s); x = x.copy()
        for k in t3.SECTORS:
            if x[t3.NAMES.index(f"contrast{k}")] < .1: x[[t3.NAMES.index(f"onset{k}"), t3.NAMES.index(f"reset{k}")]] = np.nan
        for g, use in F.SETS.items():
            c, n, _ = F.chi2(x, e, T, sT, bias, "systematic", use)
            if n: i = int(c.argmin()); reg, m = F.region(c, IX); out[f"{t}, {g}"] = dict(best=[IX[i][p] for p in ("theta", "eps", "w0w1")], chi2=float(c[i]), n=n, region=reg, n_region=m)
    return out


if __name__ == "__main__":
    k = [t3.NAMES.index(f"contrast{i}") for i in (0, 1, 2)]; out = []; GR = {g: np.array([t3.GROUP[n] == g for n in t3.NAMES]) for g in ("windows", "contrast", "branches")}; Q = {}
    def show(name, strain, kind, side, x, s, M):
        r = dict(name=name, strain=strain, kind=kind, side=side, x=x.tolist(), err=s.tolist(), neutrality=neutrality_and_one(M, 1 if side == "electrons" else -1)[0])
        if kind != "theory":       # misfit against QMC, per group of features; a window with almost no reset (depth below 0.1) has no edges, as in t3_features.py
            y = x.copy()
            for j in t3.SECTORS:
                if y[k[j]] < .1: y[[t3.NAMES.index(f"onset{j}"), t3.NAMES.index(f"reset{j}")]] = np.nan
            for q, (a, b) in Q.items(): p = (y - a) ** 2 / (s ** 2 + b ** 2); r[f"chi2 {q}"] = {g: [float(np.nansum(p[u])), int(np.isfinite(p[u]).sum())] for g, u in GR.items()}
        out.append(r); print(f"{name:26s} {side:9s} strain {strain} | neutrality {r['neutrality']:.2f} | depth at 1, 2, 3: " + "  ".join(f"{x[i]:.2f}+-{s[i]:.2f}" for i in k), {a[5:]: {g: f"{c:.0f}/{n}" for g, (c, n) in b.items()} for a, b in r.items() if a.startswith("chi2")})
    Q["QMC, local"] = t3.theory_features(t3.qmc_cascade(2))[:2]; SIDES = ((1, "electrons"), (-1, "holes"))
    for n, c, st in (("QMC, local", t3.qmc_cascade(2), 0), ("QMC, local, strained", t3.qmc_cascade(3), .15), ("QMC at K, strained", qmc_momentum("K"), .15), ("QMC at Gamma, strained", qmc_momentum("G"), .15)):
        for s, t in SIDES: show(n, st, "theory", t, *t3.theory_features(c, s)[:2], t3.view(c))
    for name, ds, pan, strain, kind in SAMPLES:
        for s, t in SIDES: show(name, strain, kind, t, *measure(ds, pan, s)[:2], view(ds, pan))

    # the nearly unstrained sample: can the instrument, the normalisation or the filling axis make the dip shallow?
    X = sheared_view("xiao2026", "fig4a"); j = k[0]; check = {}
    check["scan"] = {f"{n}, {t}": instrument_scan(c, T, s) for n, c, T in (("QMC at K, strained", qmc_momentum("K"), 4.), ("QMC, local", t3.qmc_cascade(2), 6.)) for s, t in SIDES}
    check["spread growing with filling"] = {f"{n}, {t}": twist_scan(c, T, s) for n, c, T in (("QMC at K, strained", qmc_momentum("K"), 4.), ("QMC, local", t3.qmc_cascade(2), 6.)) for s, t in SIDES}; check["blind fit, Xiao flat-band momentum"] = blind_fit()
    raw = np.nanmean(X[abs(t3.E) <= 4], 0); check["no normalisation"] = {}
    for s, t in SIDES:                                                   # same depth, read on the raw zero-bias signal
        z = gaussian_filter1d(raw[np.isfinite(raw)], .35); nu = s * t3.NU[np.isfinite(raw)]; o = np.argsort(nu); f = np.linspace(-.2, 1.45, 166); z = np.interp(f, nu[o], z[o]); a, b = [int(np.argmin(np.where(abs(f - n) <= .45, z, np.inf))) for n in (0, 1)]; check["no normalisation"][t] = float((z[a:b + 1].max() - z[b]) / (z[a:b + 1].max() + z[b]))
    check["filling axis shifted by up to 0.4"] = {t: max(neutrality_and_one(sheared_view("xiao2026", "fig4a", dnu=d), s)[1] for d in np.arange(-.4, .41, .1)) for s, t in SIDES}
    # planar tunnelling: how much signal is there at zero bias, and the (exploratory) reading beyond the 22 mV threshold of the phonon-assisted channel
    Z = sheared_view("zhang2026", "fig1b"); inner = [float(np.nanmean(abs(Z[(abs(t3.E) >= a) & (abs(t3.E) <= b)]))) for a, b in ((0, 4), (26, 35))]; check["planar: signal within 4 mV / at 26-35 mV"] = inner[0] / inner[1]; check["planar: share of negative zero-bias signal"] = float((np.nanmean(Z[abs(t3.E) <= 4], 0) < 0).mean())
    for off in (22, 24, 26):
        e = t3.E + off * np.sign(t3.E); M = sheared_view("zhang2026", "fig1b", e=e); check[f"planar, read {off} mV beyond zero"] = {t: [float(v) for v in t3.features(M, side=s)[k]] for s, t in SIDES}
    print(json.dumps(check, indent=1)); json.dump(dict(names=t3.NAMES, rows=out, check=check), open(t3.OUT / "t3_more.json", "w"))
