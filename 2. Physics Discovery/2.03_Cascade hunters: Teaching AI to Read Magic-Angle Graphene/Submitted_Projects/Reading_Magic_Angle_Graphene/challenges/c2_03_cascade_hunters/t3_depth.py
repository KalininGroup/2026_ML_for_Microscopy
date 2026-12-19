"""Task 3: is the dip at filling 1 shallow, or does our way of measuring a depth make it look so? The zero-bias line is read in three ways, on two versions of the signal,
for all samples and for the accurate theory. The three ways are tested on synthetic dips of known depth. Nothing is selected: every number is printed and saved.
depth = (reference - minimum) / (reference + minimum); the three ways differ in the reference, and in where the minimum may lie:
  one side  the rule of t3.features: lowest point within 0.45 of filling 1, against the highest signal between neutrality and that point. On a rising signal it gives 0 even if there is a dip
  lower     a true local minimum, against the lower of the two maxima beside it. On a slope it gives too little, never too much (except for noise)
  line      a true local minimum, against the straight line that joins the two maxima. On a signal that curves upwards it gives too much
The kit's accurate theory at 5.8 K is read too, but it is another model (8 bands, no order), so the difference from 11.6 K is not a pure effect of temperature.
results/wong2020_ed_fig1f.csv is the curve on which the authors mark their dips (Extended Data Fig. 1f), digitised by us: the electron side in fine gate steps is not in the kit.
python t3_depth.py -> results/t3_depth.json, printed tables"""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
import cascade_hunters as ch
import t3, t3_more

F = np.linspace(-.2, 1.75, 196); RULES = ("one side", "lower", "line"); ratio = lambda r, z: float((r - z) / (r + z)) if r + z > 0 else 0.
SIGNALS = {"normalised, 4 mV": dict(zw=4., normed=True), "as measured, 1 mV": dict(zw=1., normed=False)}                       # ours; the quantity Wong et al. plot, dI/dV at zero bias
SAMPLES = [("Xiao, flat-band momentum", "xiao2026", "fig4a"), ("Wong, AA site", "wong2020", "fig1c_low_res"), ("Wong, AA site, fine map", "wong2020", "fig1c_high_res"), ("Oh, AA site", "oh2021", "fig1c")]


def line(M, side, zw=4., normed=True):
    """Zero-bias signal of a map on the filling axis F, holes mirrored onto electrons."""
    z = np.nanmean((t3.norm(M) if normed else M)[abs(t3.E) <= zw], 0); nu = side * t3.NU; o = np.argsort(nu); z, nu = z[o], nu[o]; ok = np.isfinite(z)
    return np.interp(F, nu[ok], gaussian_filter1d(z[ok], .35)) if (ok & (nu > -.25) & (nu < 1.8)).sum() > 15 else None


def depths(z, f=F):
    """Depth at filling 1 by the three rules, and the filling of the local minimum used by 'lower' (nan: there is no local minimum)."""
    a, b = [int(np.argmin(np.where(abs(f - n) <= .45, z, np.inf))) for n in (0, 1)]; out = {"one side": ratio(z[a:b + 1].max(), z[b]), "lower": 0., "line": 0., "at": np.nan}
    for i in np.where((abs(f - 1) <= .45))[0]:
        if not (z[i] <= z[i - 1] and z[i] < z[i + 1]): continue
        l, r = a + int(np.argmax(z[a:i + 1])), i + int(np.argmax(z[i:])); low = ratio(min(z[l], z[r]), z[i])
        if low > out["lower"]: out["lower"], out["at"] = low, float(f[i])
        if l < r: out["line"] = max(out["line"], ratio(np.interp(f[i], (f[l], f[r]), (z[l], z[r])), z[i]))
    return out


def read(M, side, views=()):
    """Depths of one map for both signals; the range covers the analysis choices (energy window) and the equivalent views of the map (filling axis or instrument)."""
    out = {}
    for s, kw in SIGNALS.items():
        z = line(M, side, **kw)
        if z is None: return None
        D = [depths(z)] + [depths(line(M, side, **{**kw, "zw": w})) for w in ((3., 6.) if kw["normed"] else (.1, 2.))] + [depths(line(m, side, **kw)) for m in views]
        out[s] = {r: [D[0][r], min(d[r] for d in D), max(d[r] for d in D)] for r in RULES} | {"at": D[0]["at"]}
    return out


def follow(z, f=F):
    """A fourth reference: the peak that follows. Lowest point within 0.4 electrons of filling 1, dip or not, against the highest signal after it."""
    k = np.where(abs(f - 1) <= .4)[0]; i = k[np.argmin(z[k])]; return ratio(z[i:].max(), z[i])


def eight_band():
    """cascade_plot_1 of the kit: 8-band model, 5.8 K, no strain, no order, on a filling step of 0.1 (nearest computed filling)."""
    w, nu, A = [np.loadtxt(t3.data_dir() / "theory/qmc/cascade_plot_1" / n) for n in ("w.dat", "nu.dat", "cascades_full.dat")]
    g = np.round(np.arange(np.ceil(nu.min() * 10) / 10, nu.max() + 1e-9, .1), 1); W = np.arange(-150, 150.1, .25); A = np.array([np.interp(W, w, A[abs(nu - x).argmin()]) for x in g]); return t3.TheoryCascade(W, g, A, 0 * A, {})


if __name__ == "__main__":
    res = dict(F=F.tolist(), rows=[], lines={}, synthetic=[], follow=[]); txt = lambda q: "  ".join(f"{r} {q[r][0]:.2f} ({q[r][1]:.2f}-{q[r][2]:.2f})" for r in RULES) + f"  at {q['at']:.2f}"
    def add(name, side, M, views=()):
        q = read(M, side, views)
        if q is None: return
        t = "electrons" if side > 0 else "holes"; res["follow"].append(dict(name=name, side=t, **{s: follow(line(M, side, **kw)) for s, kw in SIGNALS.items()})); res["rows"].append(dict(name=name, side=t, **q)); res["lines"] |= {} if name.startswith("Xiao") else {f"{name}, {t}": {s: line(M, side, **kw).tolist() for s, kw in SIGNALS.items()}}      # Xiao's map has no open licence: depths only
        for s in SIGNALS: print(f"{name:26s} {t:9s} {s:18s} {txt(q[s])}")
    for n, c in (("QMC, no strain", t3.qmc_cascade(2)), ("QMC, 0.15 % strain", t3.qmc_cascade(3)), ("QMC, 8-band model, 5.8 K", eight_band()), ("QMC at K, 0.15 % strain", t3_more.qmc_momentum("K"))):
        g = np.sign(np.nansum(t3.view(c)))                            # the file at K stores the spectrum with a minus sign
        for s in (1, -1): add(n, s, g * t3.view(c), [g * t3.view(c, **v) for v in t3.VIEWS[1:]])
    for n, ds, pan in SAMPLES:
        for s in (1, -1): add(n, s, t3_more.view(ds, pan), [t3_more.view(ds, pan, dnu=d) for d in (-.05, .05)])

    # the curve in which Wong et al. mark a dip at filling 1 (shaded bars), electrons
    A = np.loadtxt(t3.OUT / "wong2020_ed_fig1f.csv", delimiter=",", skiprows=2); cal = ch.load_experiment("wong2020", "fig1c_low_res")["panel_meta"]["gate_to_filling"]; nu = (A[:, 0] - cal["V_g_cnp"]) / cal["V_per_nu"]
    f = np.linspace(.1, 1.75, 166); q = depths(np.interp(f, nu, A[:, 1]), f); k = (nu > .5) & (nu < .9); flat = np.interp(f, nu, np.where((nu > .9) & (nu < 1.1), np.maximum(A[:, 1], A[k, 1].mean()), A[:, 1])); q0 = depths(flat, f)
    res["authors_curve"] = dict(depth=q, dip_filled_in=q0, plateau_before=float(A[k, 1].mean()), minimum=float(A[(nu > .9) & (nu < 1.1), 1].min()), nu=nu.tolist(), didv_x4=A[:, 1].tolist()); res["follow"].append(dict(name="Wong, authors' curve", side="electrons", curve=follow(np.interp(f, nu, A[:, 1]), f)))
    print("\nagainst the peak that follows (normalised, raw):"); [print(f"  {q['name']:26s} {q['side']:9s}", " ".join(f"{v:.2f}" for v in list(q.values())[2:])) for q in res["follow"]]
    print("\nWong, authors' curve, electrons:", " / ".join(f"{q[r]:.2f}" for r in RULES), f"at filling {q['at']:.2f}; the same curve with the dip filled in:", " / ".join(f"{q0[r]:.2f}" for r in RULES))

    # noise of Wong's map near zero bias, from second differences along the bias
    rng = np.random.default_rng(0); x = ch.load_experiment("wong2020", "fig1c_low_res"); d = np.diff(x["didv"][abs(x["bias"]) < 8], 2, axis=0); res["noise_nS"] = noise = float(1.4826 * np.median(abs(d - np.median(d))) / 6 ** .5)
    ramp = np.interp(F, (0, 1.2, 1.75), (.08, .6, .6)); print(f"noise of one pixel of Wong's map near zero bias: {noise:.2f} nS")
    # synthetic dips: background x (1 - dip), dip of known depth (same ratio) and 0.12 electrons wide (standard deviation), on backgrounds of growing slope; the last one is the rise of Wong's electrons
    back = {f"straight, slope {s:g}": np.maximum(1 + s * (F - 1), .08) for s in (0, .5, 1, 1.5)} | {"rise of Wong's electrons": ramp}
    print("\nsynthetic dips at filling 1, true depth -> one side / lower / line")
    for n, b in back.items():
        for true in (0., .1, .2, .3, .45, .6, .84):
            keep = (1 - true) / (1 + true); z = b * (1 - (1 - keep) * np.exp(-.5 * ((F - 1) / .12) ** 2)); q = depths(z); res["synthetic"].append(dict(background=n, true=true, **q)); print(f"  {n:26s} {true:.2f} -> " + " / ".join(f"{q[r]:.2f}" for r in RULES))
    # the theory made worse, as the data could be: filling spread (standard deviation, electrons), the tip height of Wong's map (signal within 35 mV of each gate column), or its whole rise
    res["treated"] = []; tip = np.nanmean(t3.real_view("wong2020", "fig1c_low_res")[abs(t3.E) <= 35], 0); print("\ntheory made worse: one side / lower / line")
    for n, c in (("QMC, no strain", t3.qmc_cascade(2)), ("QMC, 0.15 % strain", t3.qmc_cascade(3)), ("QMC, 8-band model, 5.8 K", eight_band())):
        for s in (1, -1):
            for spread in (0, .05, .1):
                M = t3.view(c); M = t3.norm(gaussian_filter1d(M, spread / .1, axis=1) if spread else M); z = line(M, s)
                Q = {"spread only": depths(z), "and Wong's tip height": depths(line(M * tip, s, 1., False)), "and Wong's rise": depths(z / z.max() * ramp)}; t = "electrons" if s > 0 else "holes"
                for m, q in Q.items(): res["treated"].append(dict(name=n, side=t, spread=spread, how=m, **q))
                print(f"  {n:24s} {t:9s} spread {spread:.2f}: " + "; ".join(f"{m} " + "/".join(f"{q[r]:.2f}" for r in RULES) for m, q in Q.items()))
    # no dip, only noise, on the rise of the raw signal of Wong's electrons (0.35 to 2.5 nS; mean of 3 pixels within 1 mV)
    null = []
    for _ in range(2000):
        nu = t3.NU[(t3.NU > -.3) & (t3.NU < 1.85)]; z = np.interp(nu, (0, 1.2, 1.75), (.35, 2.5, 2.5)) + rng.normal(0, noise / 3 ** .5, len(nu)); q = depths(np.interp(F, nu, gaussian_filter1d(z, .35))); null.append([q[r] for r in RULES])
    res["noise_only"] = {r: [float(np.median(v)), float(np.quantile(v, .95))] for r, v in zip(RULES, np.array(null).T)}; print("no dip, only noise on Wong's rise, 'as measured': median and 95 %:", res["noise_only"])
    json.dump(res, open(t3.OUT / "t3_depth.json", "w"))
