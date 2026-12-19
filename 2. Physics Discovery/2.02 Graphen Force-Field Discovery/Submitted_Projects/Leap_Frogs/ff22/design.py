"""Idea 3: plan the next experiment from the joint posterior of bayes2d.py.

Version 2 (2026-12-16): bayes2d.py v2 takes delta_C from Susi 2016 (two-sided), and the pristine count of a movie
measures only the visible fraction eps of vacancies (refilling), so a new movie's pristine count carries no information
on delta_C and is left out of the preposterior; sigma_C bands are now two-sided.
Inputs: bayes2d.json (joint posterior of delta_Si, delta_C; run 'jump or loss, T 410/392 K, dose 20 %'), the MACE
angle-resolved threshold maps (curta_out/md_thr_*.json, 120 fs), pristine_sputter.json, dynamics.json.
Same forward model as bayes2d.py (MF + Gaussian out-of-plane velocity, T_eff 410 K next to Si / 392 K pristine), but
the electron energy E0 is scanned and the velocity grid reaches +-7 sigma (the low-kV rate lives in the thermal tail).

1. Selectivity vs voltage: per-atom Si jump cross-section 3 sigma_Si (3 C neighbours) and pristine knock-on sigma_C,
   with posterior bands (5/16/50/84/95 %). delta_C has only a lower bound, so sigma_C has only an upper band and the
   ratio jumps/damage only a lower band.
2. Preposterior: for a new movie at voltage V (same e/A^2 per frame, same numbers of 3-fold Si-frames and pristine
   C-frames as now; variants: 4x frames, beam current measured to 5 %), simulate data from the current posterior,
   update it, and report the expected posterior sd of delta_Si and the expected 5 % quantile of delta_C.
Output design.json, design.png. Usage (from ff22/): python design.py   (~10 min on 4 threads; tables cached in design_tab.npz)"""
import glob, json, os, numpy as np
from ed_angle import load_tab, make_fn
from mf import sigma_mf, emax

kB = 8.617e-5; Z, M = 6, 12.011
VOLTS = np.array([50, 60, 70, 80, 90, 100, 110, 120]) * 1e3
RUN = "jump or loss >1.1 Å | T 410/392 K | dose 20 %"
NSIM = 400


def sigma_vs_shift(fn, grid, T, E0, nv=71, nsd=7, nT=500, nphi=36):
    vr = np.sqrt(kB * T * 1.602e-19 / (M * 1.6605e-27))
    v = np.linspace(-nsd, nsd, nv) * vr; wv = np.exp(-0.5 * (v / vr) ** 2); wv /= wv.sum()
    ph = (np.arange(nphi) + 0.5) * 360 / nphi; out = np.zeros(len(grid))
    for wi, vi in zip(wv, v):
        Tm = float(emax(E0, M, vi)); Te = np.linspace(1.0, Tm, nT + 1); Tc = 0.5 * (Te[1:] + Te[:-1])
        if Tm < np.min(grid) + 5: continue  # cannot reach any threshold (all maps > 10 eV + delta)
        s = np.array([float(sigma_mf(E0, Z, M, t, vi)) if t < Tm else 0.0 for t in Te]); w = s[:-1] - s[1:]
        th = np.degrees(np.arccos(np.sqrt(Tc / Tm)))
        A = np.array([[fn(a, p) for p in ph] for a in th])
        out += wi * (Tc[None, :, None] > A[None] + grid[:, None, None]).mean(2) @ w
    return out


def tables(S, C):
    if os.path.exists("design_tab.npz"):
        z = np.load("design_tab.npz")
        if np.array_equal(z["V"], VOLTS) and np.array_equal(z["S"], S) and np.array_equal(z["C"], C): return z["sS"], z["sC"]
    files = [f for f in glob.glob("curta_out/md_thr_*.json") if "_T" not in f]
    tab_si = load_tab([f for f in files if "si_nb" in f]); tab_c = load_tab([f for f in files if "pristine" in f])
    fp, fm, fc = make_fn(tab_si, 1), make_fn(tab_si, -1), make_fn(tab_c, 1, iso=True)
    sS, sC = [], []
    for V in VOLTS:
        sS.append(0.5 * (sigma_vs_shift(fp, S, 410, V) + sigma_vs_shift(fm, S, 410, V)))
        sC.append(sigma_vs_shift(fc, C, 392, V)); print(f"{V/1e3:.0f} kV: sigma_Si(d=2) {np.interp(2, S, sS[-1]):.3g} b, "
                                                       f"sigma_C(d=4) {np.interp(4, C, sC[-1]):.3g} b", flush=True)
    sS, sC = np.array(sS), np.array(sC)
    np.savez("design_tab.npz", V=VOLTS, S=S, C=C, sS=sS, sC=sC)
    return sS, sC


def main():
    b = json.load(open("bayes2d.json")); r = b["runs"][RUN]
    S = np.array(b["grid_S"])[::2]; C = np.array(b["grid_C"])[::2]; P0 = np.array(r["joint"]); P0 /= P0.sum()
    dyn = json.load(open("dynamics.json")); D = dyn["dose_e_per_A2_frame"] * 1e-8
    rr = dyn["results"]["3f: jump or loss >1.1 Å"]; n, p = rr["n"], rr["p"]
    se = (rr["p68"][1] - rr["p68"][0]) / 2; n_si = n / max(1.0, (se / np.sqrt(p * (1 - p) / n)) ** 2)
    n_C = json.load(open("pristine_sputter.json"))["n"]
    sS, sC = tables(S, C)
    pS, pC = P0.sum(1), P0.sum(0)
    q = lambda pp, g, x: float(np.interp(x, np.cumsum(pp) / pp.sum(), g))
    out = dict(volts_kV=(VOLTS / 1e3).tolist(), n_si_eff=n_si, n_C=n_C, version=2, now=dict(
        sd_Si=float(np.sqrt((pS * S ** 2).sum() - (pS * S).sum() ** 2)), sd_C=float(np.sqrt((pC * C ** 2).sum() - (pC * C).sum() ** 2))),
        selectivity={}, designs={})
    # 1. selectivity bands: sample the posterior
    rng = np.random.default_rng(1); idx = rng.choice(P0.size, 4000, p=P0.ravel()); iS, iC = np.unravel_index(idx, P0.shape)
    for k, V in enumerate(VOLTS):
        jump = 3 * sS[k][iS]; dmg = sC[k][iC]
        rat = jump / np.maximum(dmg, 1e-9)
        out["selectivity"][f"{V/1e3:.0f}"] = dict(
            jump_b=np.percentile(jump, [5, 16, 50, 84, 95]).tolist(), pristine_b=np.percentile(dmg, [5, 16, 50, 84, 95]).tolist(),
            ratio_lower5=float(np.percentile(rat, 5)), ratio_lower16=float(np.percentile(rat, 16)),
            ratio_median=float(np.median(rat)), ratio_upper95=float(np.percentile(rat, 95)),
            jumps_per_frame=float(np.median(1 - np.exp(-jump * D))), frames_per_jump=float(1 / max(np.median(1 - np.exp(-jump * D)), 1e-12)))
    # 2. preposterior
    designs = {"repeat movie": (1, 0.20), "4x frames": (4, 0.20), "repeat, current measured (5 %)": (1, 0.05)}
    for dname, (mult, fsd) in designs.items():
        lf = np.linspace(-3, 3, 21) * fsd; wf = np.exp(-0.5 * (lf / fsd) ** 2); wf /= wf.sum(); F = np.exp(lf)
        res = []
        for k, V in enumerate(VOLTS):
            ps = np.clip(1 - np.exp(-3 * sS[k][:, None] * D * F[None]), 1e-12, 1 - 1e-12)                  # (S, f)
            sd = []
            for _ in range(NSIM):
                i = rng.choice(P0.size, p=P0.ravel()); a, c = np.unravel_index(i, P0.shape)
                fi = rng.choice(len(F), p=wf)
                ksi = rng.binomial(int(round(mult * n_si)), ps[a, fi])
                N = int(round(mult * n_si))
                Lsi = ksi * np.log(ps) + (N - ksi) * np.log(1 - ps); Lsi = np.exp(Lsi - Lsi.max())            # (S, f)
                post = P0 * np.einsum("sf,f->s", Lsi, wf)[:, None]; post /= post.sum()
                a1 = post.sum(1)
                sd.append(np.sqrt((a1 * S ** 2).sum() - (a1 * S).sum() ** 2))
            res.append(dict(kV=V / 1e3, sd_Si=float(np.mean(sd)), sd_Si_p16_84=np.percentile(sd, [16, 84]).tolist()))
            print(f"{dname:32s} {V/1e3:4.0f} kV: E[sd dSi] {np.mean(sd):.2f} (now {out['now']['sd_Si']:.2f})", flush=True)
        out["designs"][dname] = res
    json.dump(out, open("design.json", "w"), indent=1)
    plot(out)


def plot(out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    kv = VOLTS / 1e3; sel = out["selectivity"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    J = np.array([sel[f"{v:.0f}"]["jump_b"] for v in kv]); Pd = np.array([sel[f"{v:.0f}"]["pristine_b"] for v in kv])
    ax[0].fill_between(kv, J[:, 0], J[:, 4], color="C0", alpha=0.2); ax[0].fill_between(kv, J[:, 1], J[:, 3], color="C0", alpha=0.4)
    ax[0].plot(kv, J[:, 2], "C0", label="Si jump (3σ_Si)")
    ax[0].fill_between(kv, Pd[:, 0], Pd[:, 4], color="C3", alpha=0.2); ax[0].fill_between(kv, Pd[:, 1], Pd[:, 3], color="C3", alpha=0.4)
    ax[0].plot(kv, Pd[:, 2], "C3", label="pristine knock-on (δ_C from Susi 2016)")
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-5, 200); ax[0].set_xlabel("voltage (kV)"); ax[0].set_ylabel("cross-section per atom (b)")
    ax[0].legend(fontsize=7)
    ok = Pd[:, 2] > 1e-10  # below that the pristine cross-section is numerically zero: ratio undefined (no damage)
    ax[1].plot(kv[ok], [sel[f"{v:.0f}"]["ratio_median"] for v in kv[ok]], "k-", lw=2, label="median")
    ax[1].plot(kv[ok], [sel[f"{v:.0f}"]["ratio_lower5"] for v in kv[ok]], "k:", label="5 % lower bound")
    ax[1].plot(kv[ok], [sel[f"{v:.0f}"]["ratio_lower16"] for v in kv[ok]], "k--", label="16 % lower bound")
    ax[1].axhline(1, color="k", lw=0.5, ls=":")
    ax2 = ax[1].twinx(); ax2.plot(kv, [sel[f"{v:.0f}"]["frames_per_jump"] for v in kv], "C2:", label="frames per jump (median)")
    ax2.set_yscale("log"); ax2.set_ylabel("frames per Si jump (this dose/frame)", color="C2")
    ax[1].set_yscale("log"); ax[1].set_xlabel("voltage (kV)"); ax[1].set_ylabel("Si jumps per pristine knock-on (per atom)")
    ax[1].legend(fontsize=7, loc="upper right")
    for (dname, res), c in zip(out["designs"].items(), ("C0", "C1", "C2")):
        ax[2].plot(kv, [x["sd_Si"] for x in res], c + "-", label=f"sd δ_Si, {dname}")
    ax[2].axhline(out["now"]["sd_Si"], color="k", lw=0.6, label="now")
    ax[2].set_xlabel("voltage of the new movie (kV)"); ax[2].set_ylabel("expected posterior sd of δ_Si (eV)")
    ax[2].legend(fontsize=6); fig.tight_layout(); fig.savefig("design.png", dpi=150)


if __name__ == "__main__":
    import sys
    plot(json.load(open("design.json"))) if "--plot" in sys.argv else main()
