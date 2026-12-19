"""Predict the Si-jump cross-section at 60 kV (Susi 2014: 0.389 b per Si, 95% 0.244-0.629) from our MD thresholds + offset."""
import glob, sys, numpy as np
sys.path.insert(0, "."); from ed_angle import load_tab, make_fn
from mf import sigma_mf, emax
M, Z = 12.011, 6; kB = 8.617e-5
def vrms_of(Teff): return np.sqrt(kB * Teff * 1.602e-19 / (M * 1.6605e-27))
def debye_Teff(T=300.0, th=1287.0):  # 1D Debye oscillator incl. zero point: <v^2> = <E>/M -> effective kT = <E>
    w = np.linspace(1e-6, th, 4000); g = w ** 2; x = w / T
    E = np.sum(g * w * (1 / np.expm1(x) + 0.5)) / g.sum()  # in K
    return E
def sig(E0, fn, d, vr, nv=41, nT=600, nph=36):
    v = np.linspace(-4, 4, nv) * vr; wv = np.exp(-0.5 * (v / vr) ** 2); wv /= wv.sum(); ph = (np.arange(nph) + .5) * 360 / nph; out = 0
    for wi, vi in zip(wv, v):
        Tm = float(emax(E0, M, vi)); Te = np.linspace(1.0, Tm, nT + 1); Tc = .5 * (Te[1:] + Te[:-1])
        s = np.array([float(sigma_mf(E0, Z, M, t, vi)) if t < Tm else 0 for t in Te]); w = s[:-1] - s[1:]
        th = np.degrees(np.arccos(np.sqrt(Tc / Tm)))
        act = np.array([[t > fn(a, p) + d for p in ph] for t, a in zip(Tc, th)]).mean(1); out += wi * act @ w
    return out
import os, json; Td = debye_Teff(); PH = json.load(open("phonon_vz.json"))["si_nb"]["C next to Si T_eff quantum (K) x,y,z"][2]
VIB = [(l, t) for l, t in [("300K cl", 300.0), ("phonon", PH), ("Debye", Td)] if l in os.environ.get("VIB", "300K cl,phonon,Debye").split(",")]; print(f"E_max at 60 kV, v=0: {float(emax(6e4, M)):.2f} eV; Debye effective T {Td:.0f} K (vrms x{np.sqrt(Td/300):.2f})")
MAP = os.environ.get("MAP", "")  # "" = MACE-MP-0 map; "ft2_" = fine-tune v2
files = [f for f in glob.glob(f"curta_out/md_thr_{MAP}si_nb_*.json") if "_T" not in f]
tab = load_tab(files); fns = [make_fn(tab, s) for s in (1, -1)]
iso = lambda e: (lambda a, p: e)
print(f"{'thresholds':38s} {'vib':8s} {'60 kV sigma/Si (b)':>18s} {'100 kV sigma/C (b)':>18s}")
for lab, fl, d in [("MACE (no offset)", fns, 0.0), ("MACE + delta_Si 2.04 (jump or loss)", fns, 2.04),
                   ("MACE + 2.57 (pristine offset)", fns, 2.57), ("MACE + delta_Si 2.75 (clear jump)", fns, 2.75),
                   ("Susi 2014 DFT, isotropic 14.5 eV", [iso(14.5)] * 2, 0.0)]:
    for vl, Teff in VIB:
        vr = vrms_of(Teff)
        s60 = 3 * np.mean([sig(6e4, f, d, vr) for f in fl]); s100 = np.mean([sig(1e5, f, d, vr) for f in fl])
        print(f"{lab:38s} {vl:8s} {s60:18.3g} {s100:18.3g}", flush=True)
