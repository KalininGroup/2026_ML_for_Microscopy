"""Joint inversion of the movie for two MACE threshold corrections: delta_C (pristine C) and delta_Si (C next to a 3-fold Si).

Version 2 (2026-12-16): delta_C is measured on Susi et al. 2016 (Nat. Commun. 7, 13040) pristine-graphene knock-on
data, not on our movie. Our movie shows 0 pristine vacancies where Susi's measured cross-section predicts ~44
(susi2016_check.py), so most vacancies are refilled or invisible; the pristine count then measures the visible
fraction eps, not E_d. Terms, with ONE shared dose factor f for our movie:
  - Si jumps: k_si of n_si Si-frame transitions (dynamics.json, n deflated by the bootstrap design effect),
    p = 1 - exp(-3 sigma_Si(delta_Si) D f)                                     (as bayes_offset.py)
  - Susi 2016: exponential waiting doses of 7 sets (12C 85-100 kV, 13C 90-100 kV; susi2016_doses.json), E_d = MACE + delta_C,
    same velocity model as for our movie (13C v^2 scaled by Susi's 2.86/3.17), plus a constant non-knock-on background
    sigma_bg (uniform 0-5 mb, marginalised); then smoothed with a Gaussian of sd SYS_C eV for the velocity-model systematic
  - pristine C in our movie: k_C = 0 in n_C C-frames (pristine_sputter.py), Poisson mean eps * n_C * sigma_C D f, with
    eps = visible fraction of knock-on vacancies (detection x survival over two 33.5 s frames), uniform prior [0, 1]
E_d(theta, phi, side) = MACE map + delta; McKinley-Feshbach + Gaussian out-of-plane velocity, T_eff = 300 K (mf.py
default) or 392 K / 410 K (MACE phonons, pristine / next to Si; phonon_vz.py). Pristine MACE map: +z only (isotropic).
Dose prior: log-normal sd 20 % (DOSE), or flat in log f over [1/30, 3] (FREE: dose-free, only the ratio of the two rates counts).
Output bayes2d.json, bayes2d.png. The DFT corrections (RESULTS.md, CP2K) are then an independent check.
Usage (from ff22/): python bayes2d.py"""
import glob, json, numpy as np
import ed_angle
from ed_angle import load_tab, make_fn
from mf import sigma_mf, emax

DS = np.round(np.arange(-1.0, 6.0001, 0.05), 3)   # delta_Si grid (eV)
DC = np.round(np.arange(-1.0, 9.0001, 0.05), 3)   # delta_C grid (eV)
F_SD, SYS_C, EXP_PRISTINE = 0.20, 0.2, 21.1
EPS = np.linspace(0, 1, 101)
kB = 8.617e-5; E0, Z, M = 1e5, 6, 12.011


def sigma_vs_shift(fn, grid, T, nv=41, nT=600, nphi=48):
    """sigma per C (barn) for thresholds fn(theta, phi) + delta, delta in grid; out-of-plane velocity at T_eff = T."""
    vr = np.sqrt(kB * T * 1.602e-19 / (M * 1.6605e-27))
    v = np.linspace(-4, 4, nv) * vr; wv = np.exp(-0.5 * (v / vr) ** 2); wv /= wv.sum()
    ph = (np.arange(nphi) + 0.5) * 360 / nphi; out = np.zeros(len(grid))
    for wi, vi in zip(wv, v):
        Tm = float(emax(E0, M, vi)); Te = np.linspace(1.0, Tm, nT + 1); Tc = 0.5 * (Te[1:] + Te[:-1])
        s = np.array([float(sigma_mf(E0, Z, M, t, vi)) if t < Tm else 0.0 for t in Te]); w = s[:-1] - s[1:]
        th = np.degrees(np.arccos(np.sqrt(Tc / Tm)))
        A = np.array([[fn(a, p) for p in ph] for a in th])
        out += wi * (Tc[None, :, None] > A[None] + grid[:, None, None]).mean(2) @ w
    return out


def susi_like(grid, mace_c, T):
    """Likelihood of the Susi 2016 dose data vs delta_C (grid), velocity model T_eff = T for 12C."""
    D = json.load(open("susi2016_doses.json")); area = 0.0255e-18 / 1e-20  # Å^2 per atom
    v2_12 = kB * T * 1.602e-19 / (12.0 * 1.6605e-27); bg = np.linspace(0, 5e-3, 41)
    nll = np.zeros((len(grid), len(bg)))
    for iso, m, v2 in (("12", 12.0, v2_12), ("13", 13.00335, v2_12 * 2.86 / 3.17)):
        s = np.sqrt(v2); v = np.linspace(-8, 8, 801) * s; w = np.exp(-0.5 * (v / s) ** 2); w /= w.sum()
        for kv in (85, 90, 95, 100):
            if f"C{iso}U{kv}" not in D: continue
            d = np.array(D[f"C{iso}U{kv}"]); N, S = len(d), d.sum() / area
            sig = np.array([np.sum(w * sigma_mf(kv * 1e3, Z, m, mace_c + g, v)) for g in grid])  # barn
            lam = (sig[:, None] + bg[None]) * 1e-8
            nll -= N * np.log(np.maximum(lam, 1e-300)) - lam * S
    L = np.exp(-(nll - nll.min())).mean(1)
    k = np.exp(-0.5 * (np.arange(-80, 81) * (grid[1] - grid[0]) / SYS_C) ** 2)
    L = np.convolve(L, k / k.sum(), mode="same"); return L / L.max()


def q(post, grid, x):
    c = np.cumsum(post); return float(np.interp(x, c / c[-1], grid))


def main():
    dyn = json.load(open("dynamics.json")); D = dyn["dose_e_per_A2_frame"] * 1e-8  # per barn
    ps = json.load(open("pristine_sputter.json")); nC, kC = ps["n"], ps["k"]
    files = [f for f in glob.glob("curta_out/md_thr_*.json") if "_T" not in f]  # 120 fs set
    tab_si = load_tab([f for f in files if "si_nb" in f]); tab_c = load_tab([f for f in files if "pristine" in f])
    mace_c = 0.5 * sum(tab_c[(1, 0.0, 0.0)])
    fn_c = make_fn(tab_c, 1, iso=True)
    lf = np.linspace(np.log(1 / 30), np.log(3), 121)
    priors = {"dose 20 %": np.exp(-0.5 * (lf / F_SD) ** 2), "dose free": np.ones_like(lf)}
    res = dict(n_C=nC, k_C=kC, mace_pristine=mace_c, runs={})
    for key in ("jump or loss >1.1 Å", "clear jump 1.1-2.9 Å"):
        r = dyn["results"]["3f: " + key]; n, p = r["n"], r["p"]
        se = (r["p68"][1] - r["p68"][0]) / 2; neff = n / max(1.0, (se / np.sqrt(p * (1 - p) / n)) ** 2)
        for T_si, T_c in ((300, 300), (410, 392)):
            sig_si = np.mean([sigma_vs_shift(make_fn(tab_si, s), DS, T_si) for s in (1, -1)], axis=0)
            sig_c = sigma_vs_shift(fn_c, DC, T_c); L_susi = susi_like(DC, mace_c, T_c)
            Ff = np.exp(lf)
            psi = np.clip(1 - np.exp(-3 * sig_si[:, None] * D * Ff[None]), 1e-12, 1 - 1e-12)           # (S, f)
            L_si = np.exp(neff * (p * np.log(psi) + (1 - p) * np.log(1 - psi)))
            L_si /= L_si.max()
            lam = nC * sig_c[:, None, None] * D * Ff[None, :, None] * EPS[None, None, :]                 # (C, f, eps)
            L_ce = np.exp(-lam) * lam ** kC                                                              # (C, f, eps)
            L_c = L_ce.mean(2) * L_susi[:, None]                                                         # (C, f)
            for pname, pf in priors.items():
                J = L_si[:, None, :] * L_c[None, :, :] * pf[None, None, :]                               # (S, C, f)
                J /= J.sum(); pS, pC, pF = J.sum((1, 2)), J.sum((0, 2)), J.sum((0, 1))
                d = J.sum(2); Delta = DS[:, None] - DC[None, :]
                pE = np.einsum("scf,cfe->e", J, L_ce / np.maximum(L_ce.mean(2, keepdims=True), 1e-300)); pE /= pE.sum()
                dg = np.round(np.arange(-6, 6.0001, 0.05), 3); pD = np.zeros(len(dg))
                np.add.at(pD, np.clip(np.round((Delta + 6) / 0.05).astype(int), 0, len(dg) - 1), d)
                tag = f"{key} | T {T_si}/{T_c} K | {pname}"
                out = dict(delta_Si=[q(pS, DS, x) for x in (0.025, 0.16, 0.5, 0.84, 0.975)],
                           delta_C=[q(pC, DC, x) for x in (0.025, 0.16, 0.5, 0.84, 0.975)],
                           Ed_C=[mace_c + q(pC, DC, x) for x in (0.025, 0.16, 0.5, 0.84, 0.975)],
                           log10_f=[q(pF, lf / np.log(10), x) for x in (0.025, 0.5, 0.975)],
                           P_Delta_lt0=float(d[Delta < 0].sum()),
                           Delta_SiminusC=[q(pD, dg, x) for x in (0.025, 0.16, 0.5, 0.84, 0.975)],
                           eps_visible_95=q(pE, EPS, 0.95), eps_visible_68=q(pE, EPS, 0.68),
                           sigma_C_at_21p1_b=float(np.interp(EXP_PRISTINE - mace_c, DC, sig_c)),
                           expected_vac_at_21p1=float(nC * np.interp(EXP_PRISTINE - mace_c, DC, sig_c) * D),
                           post_S=pS.tolist(), post_C=pC.tolist(), joint=d[::2, ::2].tolist())
                if pname == "dose free":  # delta_Si given a fixed dose factor f (Si and C terms factorise given f)
                    pSf = L_si / L_si.sum(0, keepdims=True)
                    out["dose_ridge"] = dict(f=Ff[::4].tolist(), delta_Si=[[q(pSf[:, i], DS, x) for x in (0.025, 0.5, 0.975)]
                                                                         for i in range(0, len(Ff), 4)], post_f=pF.tolist())
                res["runs"][tag] = out
                print(f"{tag:60s} dSi {out['delta_Si'][2]:.2f} [95 % {out['delta_Si'][0]:.2f},{out['delta_Si'][4]:.2f}]  "
                      f"dC {out['delta_C'][2]:.2f} [95 % {out['delta_C'][0]:.2f},{out['delta_C'][4]:.2f}] "
                      f"(E_d,C >= {out['Ed_C'][0]:.1f})  log10 f {out['log10_f'][1]:+.2f} [{out['log10_f'][0]:+.2f},{out['log10_f'][2]:+.2f}]"
                      f"  P(dSi<dC) {out['P_Delta_lt0']:.2f}  dSi-dC {out['Delta_SiminusC'][2]:+.2f} "
                      f"[{out['Delta_SiminusC'][0]:+.2f},{out['Delta_SiminusC'][4]:+.2f}]  visible eps < {out['eps_visible_95']:.3f} (95 %)")
    res.update(grid_S=DS.tolist(), grid_C=DC.tolist(), sys_C=SYS_C, dose_sd=F_SD, version=2)
    json.dump(res, open("bayes2d.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, pname in zip(axs, priors):
        r = res["runs"][f"jump or loss >1.1 Å | T 410/392 K | {pname}"]; Jd = np.array(r["joint"])
        ax.contourf(DC[::2], DS[::2], Jd / Jd.max(), levels=[0.05, 0.3, 0.6, 1.0], cmap="Blues")
        ax.axvline(EXP_PRISTINE - mace_c, color="k", ls=":", lw=1, label="21.1 eV (Susi 2016, published)")
        ax.plot(DS, DS, "k--", lw=0.8, label="constant offset")
        ax.plot([4.82, 3.6], [1.80, 1.80], "r-", lw=2, label="DFT (RKS → +spin)")  # +/-z mean of si_nb DFT shifts
        ax.set_xlabel("δ_C pristine (eV)"); ax.set_ylabel("δ_Si, C next to Si (eV)"); ax.set_title(pname, fontsize=9)
        ax.set_xlim(-1, 6); ax.set_ylim(-1, 6)
    axs[0].legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig("bayes2d.png", dpi=150)
    # delta_Si vs the movie's dose factor (C5 check: dose and threshold trade off)
    fig, ax = plt.subplots(figsize=(5, 3.6)); ax2 = ax.twinx()
    for key, c in (("jump or loss >1.1 Å", "C0"), ("clear jump 1.1-2.9 Å", "C1")):
        r = res["runs"][f"{key} | T 410/392 K | dose free"]["dose_ridge"]; f = np.array(r["f"]); d = np.array(r["delta_Si"])
        ax.fill_between(f, d[:, 0], d[:, 2], color=c, alpha=0.2); ax.plot(f, d[:, 1], c, label=key)
    ax2.plot(np.exp(lf), np.exp(-0.5 * (lf / F_SD) ** 2), "k--", lw=0.8, label="20 % dose prior")
    ax2.set_ylim(0, 1.05); ax2.set_yticks([]); ax.set_xscale("log"); ax.axvline(1, color="grey", lw=0.5)
    ax.set_xlabel("dose factor f (true / nominal 6.33e5 e/Å² per frame)"); ax.set_ylabel("δ_Si (eV), median and 95 %")
    ax.legend(fontsize=7, loc="upper left"); ax2.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig("bayes_dose.png", dpi=150)


if __name__ == "__main__":
    main()
