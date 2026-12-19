"""Out-of-plane velocity spread of the C next to Si from the MACE phonon spectrum (Susi 2016 approach).
Finite-difference Hessian (central, 0.01 A) of the MACE-relaxed cells -> harmonic modes -> per-atom <v^2> with quantum
statistics (zero-point included): <v_iz^2> = sum_k |e_k,iz|^2 (hbar w_k / 2) coth(hbar w_k / 2kT) / m_i.
Reported as an effective temperature T_eff = m <v_z^2> / kB, which mf.py's Gaussian velocity average takes directly
(a thermal harmonic oscillator has a Gaussian velocity distribution, quantum or classical).
Writes phonon_vz.json. Usage: DEVICE=cuda python phonon_vz.py"""
import json, os, time, numpy as np
from ase.io import read
import torch
if not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = torch._dynamo.is_compiling
from mace.calculators import mace_mp
HBAR, KB, AMU, EV = 1.054571817e-34, 1.380649e-23, 1.66053906660e-27, 1.602176634e-19
calc = mace_mp(model="medium", default_dtype="float64", device=os.environ.get("DEVICE", "cuda"))
H_STEP = 0.01


def hessian(a):
    a = a.copy(); a.calc = calc; x0 = a.positions.copy(); n = len(a); H = np.zeros((3 * n, 3 * n))
    for i in range(n):
        for c in range(3):
            fs = []
            for s in (1, -1):
                a.positions = x0.copy(); a.positions[i, c] += s * H_STEP; fs.append(a.get_forces().ravel())
            H[3 * i + c] = -(fs[0] - fs[1]) / (2 * H_STEP)
    a.positions = x0
    return 0.5 * (H + H.T), np.abs(a.get_forces()).max()


def v2(a, H, T):
    m = np.repeat(a.get_masses(), 3); D = H / np.sqrt(np.outer(m, m))
    w2, e = np.linalg.eigh(D); w = np.sqrt(np.abs(w2) * EV / 1e-20 / AMU)  # rad/s
    ok = w2 > 1e-4  # drop the 3 translations and any soft/imaginary mode
    x = HBAR * w[ok] / (2 * KB * T)
    E_q = HBAR * w[ok] / 2 / np.tanh(x); E_c = np.full(ok.sum(), KB * T)  # 2 x mean kinetic energy per mode
    out = {}
    for lab, E in (("quantum", E_q), ("classical", E_c)):
        vv = (e[:, ok] ** 2 * E[None]).sum(1) / (m * AMU)  # m^2/s^2 per Cartesian component
        out[lab] = vv.reshape(-1, 3)
    freq = w / (2 * np.pi * 2.99792458e10)  # cm^-1
    return out, freq, int((w2 < -1e-4).sum())


res = {"T": 300.0, "step_A": H_STEP}
for case, f in (("pristine", "models/pristine.extxyz"), ("si_nb", "models/Si_sub3.extxyz")):
    a = read(f); t = time.time(); H, fmax = hessian(a); vv, freq, nimag = v2(a, H, 300.0)
    sym = np.array(a.get_chemical_symbols())
    if case == "si_nb":
        si = int(np.where(sym == "Si")[0][0]); d = a.get_distances(si, range(len(a)), mic=True); nb = [int(i) for i in np.argsort(d)[1:4]]
        sel = {"C next to Si": nb, "Si": [si]}
    else:
        sel = {"C (all)": list(range(len(a)))}
    r = {"fmax_eV_A": float(fmax), "n_imag": nimag, "max_freq_cm": float(freq.max()), "wall_s": round(time.time() - t)}
    for lab, idx in sel.items():
        mm = a.get_masses()[idx][:, None] * AMU
        for st in ("quantum", "classical"):
            Teff = (mm * vv[st][idx] / KB).mean(0)  # x, y, z
            r[f"{lab} T_eff {st} (K) x,y,z"] = Teff.round(1).tolist()
    res[case] = r; print(case, json.dumps(r, indent=1), flush=True)
json.dump(res, open("phonon_vz.json", "w"), indent=1)
