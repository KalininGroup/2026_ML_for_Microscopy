"""Test our threshold + cross-section model on the pristine-graphene knock-on data of Susi et al., Nat. Commun. 7, 13040
(2016): 12C at 85-100 kV, 13C at 90-100 kV, Nion UltraSTEM100, ~1x1 nm^2 fields irradiated until the first vacancy.

Input susi2016_doses.json: the per-series doses to the first displacement (electrons per field), taken from their
Supplementary Data 2 (Mathematica notebook, lists C12U85 ... C13U100; extracted with a regex, N per set matches their
Supplementary Table 1). Area per atom 0.0255 nm^2 as in their notebook.
1. Measured sigma per set: waiting doses are exponential, so sigma_hat = N / (rho * sum D), exact 95 % CI from chi^2(2N).
2. Our forward model (mf.py McKinley-Feshbach, Gaussian out-of-plane velocity, integrated to +-8 sd as in the paper)
   with (a) their DFT phonon <v_z^2> = 3.17e5 / 2.86e5 m^2/s^2 (12C/13C) -> must reproduce their theory column at
   21.14 eV; (b) our MACE phonons, T_eff 392 K for pristine 12C (13C scaled by their ratio 2.86/3.17).
3. Maximum-likelihood E_d for both velocity models, alone and with a constant non-knock-on background sigma_bg.
4. Our threshold values (MACE, CP2K PBE RKS, RKS + spin correction, the bound from our movie) scored against the data.
5. What Susi's measured 100 kV 12C sigma means for our movie: expected pristine vacancies = n_C-frames x dose x sigma.
Output susi2016_check.json, susi2016_check.png. Usage (from ff22/): python susi2016_check.py   (~1 min)"""
import json, numpy as np
from scipy.stats import chi2
from mf import sigma_mf

AREA = 0.0255e-18 / 1e-20  # Å^2 per atom (Susi notebook: 0.0255 nm^2)
SETS = [("12C", 85), ("12C", 90), ("12C", 95), ("12C", 100), ("13C", 90), ("13C", 95), ("13C", 100)]
MASS = {"12C": 12.0, "13C": 13.00335}
PAPER = {("12C", 85): (1.2, 0.2), ("12C", 90): (10.9, 5.3), ("12C", 95): (56.6, 59.1), ("12C", 100): (328, 340.1),
         ("13C", 90): (2.0, 0.05), ("13C", 95): (2.1, 1.4), ("13C", 100): (13.3, 18.3)}  # mb: (STEM, their theory 21.14 eV)
V2_SUSI = {"12C": 3.17e5, "13C": 2.86e5}
kB, AMU_KG = 1.380649e-23, 1.66054e-27
V2_MACE = {"12C": kB * 392 / (12.0 * AMU_KG)}; V2_MACE["13C"] = V2_MACE["12C"] * 2.86 / 3.17
OURS = {"MACE-MP-0 (18.53)": 18.53, "CP2K PBE RKS (23.35)": 23.35, "PBE + spin corr. (22.15)": 22.15,
        "Susi GPAW PBE (21.88)": 21.88, "our movie 5 % bound (22.6)": 22.6}
N_MOVIE, DOSE_MOVIE = 21116, 633389.0  # pristine C-frames (pristine_sputter.json), e/Å^2 per frame (dynamics.json)

D = json.load(open("susi2016_doses.json"))
key = lambda iso, kv: f"C{iso[:2]}U{kv}"


def sig_th(kv, iso, Ed, v2, nsd=8, nv=1601):
    s = np.sqrt(v2); v = np.linspace(-nsd, nsd, nv) * s; w = np.exp(-0.5 * (v / s) ** 2); w /= w.sum()
    return float(np.sum(w * sigma_mf(kv * 1e3, 6, MASS[iso], Ed, v)))  # barn


meas = {}
for iso, kv in SETS:
    d = np.array(D[key(iso, kv)]); N, S = len(d), d.sum() / AREA  # S: summed dose in e/Å^2
    meas[(iso, kv)] = dict(N=N, sum_dose=S, sigma=N / S * 1e8 * 1e3,  # mb (1 Å^2 = 1e8 b)
                           lo=chi2.ppf(0.025, 2 * N) / (2 * S) * 1e11, hi=chi2.ppf(0.975, 2 * N) / (2 * S) * 1e11)
print("set        N   sigma (mb) [95 % CI]        paper STEM | theory 21.14 eV: paper / ours (their v^2) / ours (MACE v^2)")
for iso, kv in SETS:
    m = meas[(iso, kv)]
    print(f"{iso} {kv:3d} kV {m['N']:3d}  {m['sigma']:8.3g} [{m['lo']:.3g}, {m['hi']:.3g}]   {PAPER[(iso, kv)][0]:8.3g} | "
          f"{PAPER[(iso, kv)][1]:8.3g} / {1e3 * sig_th(kv, iso, 21.14, V2_SUSI[iso]):8.3g} / {1e3 * sig_th(kv, iso, 21.14, V2_MACE[iso]):8.3g}")

EG = np.arange(19.0, 24.001, 0.01)
TAB = {name: np.array([[sig_th(kv, iso, e, v2[iso]) for e in EG] for iso, kv in SETS]) for name, v2 in
       [("their v^2 (T_eff 457 K)", V2_SUSI), ("MACE v^2 (T_eff 392 K)", V2_MACE)]}
Nv = np.array([meas[s]["N"] for s in SETS]); Sv = np.array([meas[s]["sum_dose"] for s in SETS])


def nll(sig_b):  # sig in barn, shape (sets, ...): exponential waiting doses
    lam = np.maximum(sig_b, 1e-30) * 1e-8  # Å^2
    return -(Nv[:, None] * np.log(lam) - lam * Sv[:, None]).sum(0)


out = dict(measured={f"{i} {k}": meas[(i, k)] for i, k in SETS}, fits={}, ours={})
BG = np.linspace(0, 5e-3, 201)  # barn
for name, T in TAB.items():
    L = nll(T); i = L.argmin(); ci = EG[L - L.min() < 1.92]
    L2 = np.array([nll(T + b) for b in BG]); j, k = np.unravel_index(L2.argmin(), L2.shape)
    prof = L2.min(0); ci2 = EG[prof - prof.min() < 1.92]; bgp = L2.min(1); cib = BG[bgp - bgp.min() < 1.92]
    pred = T[:, i] * 1e3
    out["fits"][name] = dict(Ed=EG[i], Ed_ci=[ci.min(), ci.max()], Ed_bg=EG[k], Ed_bg_ci=[ci2.min(), ci2.max()],
                             bg_mb=BG[j] * 1e3, bg_ci_mb=[cib.min() * 1e3, cib.max() * 1e3],
                             dNLL_bg=float(L.min() - L2.min()), pred_mb=pred.tolist())
    f = out["fits"][name]
    print(f"\n{name}: ML E_d = {f['Ed']:.2f} [{f['Ed_ci'][0]:.2f}, {f['Ed_ci'][1]:.2f}] eV;  with background: "
          f"E_d = {f['Ed_bg']:.2f} [{f['Ed_bg_ci'][0]:.2f}, {f['Ed_bg_ci'][1]:.2f}], sigma_bg = {f['bg_mb']:.2f} "
          f"[{f['bg_ci_mb'][0]:.2f}, {f['bg_ci_mb'][1]:.2f}] mb, -dlogL = {f['dNLL_bg']:.1f}")
    print("   per set obs/pred at ML E_d:", " ".join(f"{iso[:2]}/{kv}:{meas[(iso, kv)]['sigma'] / p:.2g}" for (iso, kv), p in zip(SETS, pred)))
    for lab, e in OURS.items():
        ie = np.argmin(abs(EG - e)); r = [meas[s]["sigma"] / (T[n, ie] * 1e3) for n, s in enumerate(SETS)]
        out["ours"].setdefault(lab, {})[name] = dict(dNLL=float(L[ie] - L.min()), obs_over_pred=r)
        print(f"   {lab:28s} -dlogL vs best {L[ie] - L.min():8.1f}   obs/pred 12C 100 kV {r[3]:.3g}, 13C 100 kV {r[6]:.3g}")

m = meas[("12C", 100)]; mu = N_MOVIE * DOSE_MOVIE * 1e-8 / 1e3  # expected count per mb
out["movie"] = dict(expected=mu * m["sigma"], lo=mu * m["lo"], hi=mu * m["hi"], observed=0,
                    sigma_eff_95_mb=3.0 / mu, survival_95=3.0 / (mu * m["lo"]))
print(f"\nOur movie (100 kV, natural C): Susi's 12C 100 kV sigma predicts {out['movie']['expected']:.0f} "
      f"[{out['movie']['lo']:.0f}, {out['movie']['hi']:.0f}] pristine knock-ons; observed 0 (no holes either). "
      f"Upper limit sigma_eff < {out['movie']['sigma_eff_95_mb']:.0f} mb (95 %), i.e. < {100 * out['movie']['survival_95']:.0f} % "
      f"of knock-on vacancies survive to be seen in the next two 33.5 s frames.")
json.dump(out, open("susi2016_check.json", "w"), indent=1, default=float)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
VV = np.linspace(80, 102, 45)
for a, (name, v2) in zip(ax, [("their v^2 (T_eff 457 K)", V2_SUSI), ("MACE v^2 (T_eff 392 K)", V2_MACE)]):
    f = out["fits"][name]
    for iso, col in [("12C", "C0"), ("13C", "C3")]:
        for e, ls, lab in [(f["Ed"], "-", f"ML {f['Ed']:.2f} eV"), (22.15, "--", "PBE+spin 22.15"), (23.35, ":", "PBE RKS 23.35"), (18.53, "-.", "MACE 18.53")]:
            a.plot(VV, [1e3 * sig_th(v, iso, e, v2[iso], nv=801) for v in VV], ls, color=col, lw=1, label=f"{iso} {lab}" if iso == "12C" else None)
        ks = [kv for i, kv in SETS if i == iso]; mm = [meas[(iso, kv)] for kv in ks]
        a.errorbar(ks, [x["sigma"] for x in mm], yerr=[[x["sigma"] - x["lo"] for x in mm], [x["hi"] - x["sigma"] for x in mm]],
                   fmt="s", color=col, capsize=3, label=f"{iso} Susi 2016 STEM")
    a.set_yscale("log"); a.set_ylim(1e-3, 3e3); a.set_xlabel("acceleration voltage (kV)"); a.set_ylabel("displacement cross-section (mb)")
    a.set_title(name, fontsize=10); a.legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig("susi2016_check.png", dpi=130)
