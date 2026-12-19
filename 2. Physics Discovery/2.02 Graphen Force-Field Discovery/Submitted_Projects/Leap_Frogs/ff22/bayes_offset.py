"""Invert the movie for the MACE threshold error at the Si site (idea 1 of the 'beyond the literature' list).

Forward model (as ed_angle.py): E_d(theta, phi, side) = MACE(theta, phi, side) + delta_Si for the C next to a 3-fold Si;
McKinley-Feshbach + 300 K thermal velocity -> sigma per C (+z/-z averaged) -> p = 1 - exp(-3 sigma dose f).
Unknowns: delta_Si (flat prior) and a dose factor f (log-normal, sd 20 %: the dose comes from the 20 pA / 33.5 s per frame
of Valleti 2021, not measured here). Data: k of n Si-frame transitions with a jump (si_disp.pkl via dynamics.json);
frames are correlated, so n is deflated by the design effect of the 5-frame block bootstrap in dynamics.py.
Pristine reference: delta_C = 21.1 eV (measured, Meyer 2012) - MACE pristine mid-bracket, sd 0.25 eV (assumed).
Output: posterior of delta_Si and of Delta = delta_Si - delta_C. Delta = 0 means a constant offset works.
If the DFT kicks give the true error at the Si (delta_DFT), then eps = delta_DFT - delta_Si is the extra (non-knock-on,
e.g. electronic excitation) lowering of E_d needed to explain the movie.
Usage (from ff22/): python bayes_offset.py  -> bayes_offset.json, bayes_offset.png"""
import glob, json, numpy as np
from ed_angle import load_tab, make_fn, VRMS, E0, Z, M
from mf import sigma_mf, emax

D_GRID = np.round(np.arange(-1.0, 6.0001, 0.02), 3)  # delta_Si grid (eV)
F_SD = 0.20                                          # dose uncertainty (log-normal sd)
EXP_PRISTINE, EXP_SD = 21.1, 0.25                    # measured pristine E_d and assumed sd of delta_C (eV)
SETS = {"120 fs": lambda f: "_T" not in f, "200 fs + relax": lambda f: f.endswith("_T200_q.json")}


def sigma_vs_shift(fn, nv=41, nT=800, nphi=72):
    """sigma per C (barn) for thresholds fn(theta, phi) + delta, for every delta in D_GRID (as mf.sigma_dir_thermal)."""
    v = np.linspace(-4, 4, nv) * VRMS; wv = np.exp(-0.5 * (v / VRMS) ** 2); wv /= wv.sum()
    ph = (np.arange(nphi) + 0.5) * 360 / nphi; out = np.zeros(len(D_GRID))
    for wi, vi in zip(wv, v):
        Tm = float(emax(E0, M, vi)); Te = np.linspace(1.0, Tm, nT + 1); Tc = 0.5 * (Te[1:] + Te[:-1])
        s = np.array([float(sigma_mf(E0, Z, M, t, vi)) if t < Tm else 0.0 for t in Te]); w = s[:-1] - s[1:]
        th = np.degrees(np.arccos(np.sqrt(Tc / Tm)))
        A = np.array([[fn(a, p) for p in ph] for a in th])  # E_d at each (T bin, azimuth), computed once
        act = (Tc[None, :, None] > A[None] + D_GRID[:, None, None]).mean(2)  # (delta, T)
        out += wi * act @ w
    return out


def main():
    dyn = json.load(open("dynamics.json")); DOSE = dyn["dose_e_per_A2_frame"]
    obs = {}
    for key in ("jump or loss >1.1 Å", "clear jump 1.1-2.9 Å"):
        r = dyn["results"]["3f: " + key]; n, p = r["n"], r["p"]
        se_bs = (r["p68"][1] - r["p68"][0]) / 2; deff = max(1.0, (se_bs / np.sqrt(p * (1 - p) / n)) ** 2)
        obs[key] = dict(n=n, k=round(p * n), p=p, deff=deff, n_eff=n / deff)
    lf = np.linspace(-3, 3, 61) * F_SD; wf = np.exp(-0.5 * (lf / F_SD) ** 2); wf /= wf.sum()
    rng = np.random.default_rng(0); res = {}
    for set_name, keep in SETS.items():
        files = [f for f in glob.glob("curta_out/md_thr_*.json") if keep(f)]
        tab_si = load_tab([f for f in files if "si_nb" in f]); tab_c = load_tab([f for f in files if "pristine" in f])
        lo, hi = tab_c[(1, 0.0, 0.0)]; d_c = EXP_PRISTINE - 0.5 * (lo + hi)
        sig = np.mean([sigma_vs_shift(make_fn(tab_si, s)) for s in (1, -1)], axis=0)  # +z/-z averaged
        res[set_name] = dict(delta_C=d_c, sigma_C_b=dict(zip(map(float, D_GRID), sig.tolist())))
        for key, o in obs.items():
            p = 1 - np.exp(-3 * sig[:, None] * 1e-8 * DOSE * np.exp(lf)[None])  # (delta, f)
            p = np.clip(p, 1e-9, 1 - 1e-9)
            loglik = o["n_eff"] * (o["p"] * np.log(p) + (1 - o["p"]) * np.log(1 - p))
            like = (np.exp(loglik - loglik.max()) * wf).sum(1); post = like / like.sum()
            cdf = np.cumsum(post); q = lambda x: float(np.interp(x, cdf, D_GRID))
            ds = rng.choice(D_GRID, 200000, p=post) - rng.normal(d_c, EXP_SD, 200000)  # Delta = delta_Si - delta_C
            res[set_name][key] = dict(
                obs=o, post=post.tolist(), delta_Si_median=q(0.5), delta_Si_68=[q(0.16), q(0.84)], delta_Si_95=[q(0.025), q(0.975)],
                Delta_median=float(np.median(ds)), Delta_68=np.percentile(ds, [16, 84]).tolist(),
                Delta_95=np.percentile(ds, [2.5, 97.5]).tolist(), P_Delta_lt0=float((ds < 0).mean()))
            r = res[set_name][key]
            print(f"{set_name:15s} {key:22s} (n_eff {o['n_eff']:.0f} of {o['n']}, k/n {o['p']:.3f}): "
                  f"delta_Si {r['delta_Si_median']:.2f} eV [68 % {r['delta_Si_68'][0]:.2f}-{r['delta_Si_68'][1]:.2f}, "
                  f"95 % {r['delta_Si_95'][0]:.2f}-{r['delta_Si_95'][1]:.2f}]; delta_C {d_c:.2f}; "
                  f"Delta {r['Delta_median']:+.2f} [95 % {r['Delta_95'][0]:+.2f}, {r['Delta_95'][1]:+.2f}], P(Delta<0) {r['P_Delta_lt0']:.2f}")
    json.dump(dict(grid=D_GRID.tolist(), dose=DOSE, dose_sd=F_SD, exp_pristine=EXP_PRISTINE, delta_C_sd=EXP_SD, sets=res),
              open("bayes_offset.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for (set_name, r), c in zip(res.items(), ("C0", "C1")):
        for key, ls in (("jump or loss >1.1 Å", "-"), ("clear jump 1.1-2.9 Å", ":")):
            ax.plot(D_GRID, np.array(r[key]["post"]) / 0.02, c, ls=ls, label=f"{set_name}, {key}")
        x = np.linspace(-1, 6, 400)
        ax.plot(x, np.exp(-0.5 * ((x - r["delta_C"]) / EXP_SD) ** 2) / (EXP_SD * np.sqrt(2 * np.pi)), c, lw=0.8, alpha=0.5)
    ax.set_xlabel("MACE threshold correction δ (eV)"); ax.set_ylabel("posterior density (1/eV)")
    ax.set_title("C next to Si (from the movie) vs pristine C (thin: from measured 21.1 eV)", fontsize=9)
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig("bayes_offset.png", dpi=150)


if __name__ == "__main__":
    main()
