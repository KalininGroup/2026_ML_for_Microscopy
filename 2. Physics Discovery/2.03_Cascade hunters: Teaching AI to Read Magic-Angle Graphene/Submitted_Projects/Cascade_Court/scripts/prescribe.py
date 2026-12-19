"""What to measure next on each real sample, and how much energy broadening the measurement can afford.

For every real panel, in the theory's own frame (filling nu, energy E; no instrument nuisance):
  * the plausible IPT cascades (bootstrap probability of the blind fit) are rendered row by row, and their
    disagreement per filling, D(nu) = 1 - |sum_k p_k t_k(nu)|^2 for unit spectra t_k, says where a new spectrum
    would best tell them apart;
  * the two CT-QMC references (no strain, 0.15 % heterostrain) give the strain contrast per filling,
    C(nu) = 1 - <t_strained, t_unstrained>;
  * both are compared with the fillings the panel actually covers, and the best unmeasured 1-unit filling window
    is named;
  * an energy-resolution budget: the separation of the two leading IPT cascades, and of strained vs unstrained,
    after extra thermal and lock-in broadening with the organisers' own kernels (cascade_hunters broaden), over a
    grid of temperatures and lock-in modulation amplitudes.
Spectra are compared like the real-data fits: 1 meV smoothing, 10 meV high-pass, |E| <= 50 meV.

    python scripts/prescribe.py --out results/prescription.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cascade_hunters.io import load_theory
from cascade_hunters._pseudoexp import broaden, KB
from court.library import VARIANTS, smear_nu, FINE, SMOOTH
from court.qmc import load_qmc

ROOT = Path(__file__).resolve().parents[1]
NU = np.round(np.arange(-3.9, 3.9001, 0.1), 2)
T_GRID = [0.3, 1.0, 2.0, 4.2, 6.0, 8.0, 10.0, 12.0]           # K
VRMS_GRID = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]    # mV rms (peak = sqrt(2) x rms)


def rows_on_grid(c, variant, emax, highpass, T_exp=0.0, V_peak=0.0):
    """Unit spectra (len(NU), nE) of cascade c, nearest theory row per grid filling, on |E| <= emax."""
    v = dict(variant)
    L = c.Af + v["r_cf"] * c.Ac
    L = smear_nu(L, c.nu, v["sigma_nu"])
    T_tot = v["T_exp"] + T_exp
    Vm = float(np.hypot(v["V_mod"], V_peak))
    if T_tot > 0 or Vm > 0 or v["sigma_E"] > 0:
        L = broaden(L, c.w, T_tot, Vm, v["sigma_E"])
    pad = 3 * highpass + 3
    u = np.round(np.arange(-emax - pad, emax + pad + FINE / 2, FINE), 1)
    R = np.array([np.interp(u, c.w, row) for row in L])
    R = gaussian_filter1d(R, SMOOTH / FINE, axis=1)
    R = R - gaussian_filter1d(R, highpass / FINE, axis=1)
    keep = np.abs(u) <= emax + 1e-9
    R = R[:, keep][:, ::8]                                     # 0.8 mV steps, like the compared grid
    idx = np.abs(np.asarray(c.nu)[None, :] - NU[:, None]).argmin(1)
    X = R[idx]
    X = X - X.mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def best_window(D, ok, width=10):
    """Start index of the contiguous window of `width` grid fillings with the largest sum of D over unmeasured rows."""
    s = np.convolve(np.where(ok, D, 0.0), np.ones(width), mode="valid")
    i = int(np.argmax(s))
    return i, float(s[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=str(ROOT / "results" / "real.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "prescription.json"))
    ap.add_argument("--mass", type=float, default=0.9, help="IPT candidates kept: smallest set with this bootstrap mass")
    a = ap.parse_args()
    R = json.loads(Path(a.real).read_text())
    emax, hp = float(R["emax"]), float(R["highpass"])
    var = {v["name"]: v for v in VARIANTS}
    off = var["off"]
    q_u, q_s = load_qmc("qmc_unstrained"), load_qmc("qmc_strained")
    cache = {}

    def casc(name):
        if name not in cache:
            cache[name] = load_theory(name)
        return cache[name]

    # strain contrast and its resolution budget do not depend on the panel
    tu, ts = rows_on_grid(q_u, off, emax, hp), rows_on_grid(q_s, off, emax, hp)
    C = 1.0 - (tu * ts).sum(1)
    S_strain = [[float(np.mean(1.0 - (rows_on_grid(q_u, off, emax, hp, T, np.sqrt(2) * vr) *
                                      rows_on_grid(q_s, off, emax, hp, T, np.sqrt(2) * vr)).sum(1)))
                 for vr in VRMS_GRID] for T in T_GRID]
    out = dict(nu=NU.tolist(), emax=emax, highpass=hp, T_grid=T_GRID, Vrms_grid=VRMS_GRID, kB_meV_per_K=KB,
               strain_contrast=C.round(5).tolist(), strain_budget=np.round(S_strain, 5).tolist(), panels=[])
    print(f"strain contrast: max {C.max():.3f} at nu = {NU[int(np.argmax(C))]:+.1f}; "
          f"budget corner {S_strain[0][0]:.4f} -> {S_strain[-1][-1]:.4f}", flush=True)

    for P in R["panels"]:
        p = np.asarray(P["p_boot"], float)
        names = P["names"][:len(p)]
        order = np.argsort(-p)
        keep, mass = [], 0.0
        for k in order:
            keep.append(int(k)); mass += p[k]
            if mass >= a.mass or len(keep) >= 12:
                break
        w = p[keep] / p[keep].sum()
        vname = P["fit"].get("variant", "hard")
        T = [rows_on_grid(casc(names[k]), var[vname], emax, hp) for k in keep]
        mean = sum(wk * t for wk, t in zip(w, T))
        D = 1.0 - (mean * mean).sum(1)
        nu_fit = np.asarray([x for x in P["nu_fit"] if x is not None], float)
        covered = np.array([np.any(np.abs(nu_fit - v) <= 0.051) for v in NU]) if len(nu_fit) else np.zeros(len(NU), bool)
        lo, hi = float(nu_fit.min()), float(nu_fit.max())
        inside = (NU >= lo - 1e-9) & (NU <= hi + 1e-9)
        ok = ~covered
        iw, sw = best_window(D, ok)
        jw, sc = best_window(C, ok)
        share_out_D = float(D[~inside].sum() / D.sum()) if D.sum() > 0 else 0.0
        share_out_C = float(C[~inside].sum() / C.sum())
        # resolution budget for the two leading IPT cascades
        a1, a2 = names[keep[0]], names[keep[1]]
        S_ipt = [[float(np.mean(1.0 - (rows_on_grid(casc(a1), var[vname], emax, hp, Tt, np.sqrt(2) * vr) *
                                       rows_on_grid(casc(a2), var[vname], emax, hp, Tt, np.sqrt(2) * vr)).sum(1)[inside]))
                  for vr in VRMS_GRID] for Tt in T_GRID]
        rec = dict(label=P["label"], dataset=P["dataset"], panel=P["panel"], variant=vname,
                   candidates=[dict(name=names[k], p=float(p[k])) for k in keep], mass=float(mass),
                   measured=[lo, hi], covered=covered.tolist(), disagreement=D.round(5).tolist(),
                   next_window_ipt=[float(NU[iw]), float(NU[iw + 9]), sw / max(D[ok].sum(), 1e-12)],
                   next_window_strain=[float(NU[jw]), float(NU[jw + 9]), sc / max(C[ok].sum(), 1e-12)],
                   share_outside_ipt=share_out_D, share_outside_strain=share_out_C,
                   leading_pair=[a1, a2], ipt_budget=np.round(S_ipt, 5).tolist())
        out["panels"].append(rec)
        print(f"{P['label']}: measured nu {lo:+.2f}..{hi:+.2f}; IPT window {rec['next_window_ipt']}; "
              f"strain window {rec['next_window_strain']}; outside share IPT {share_out_D:.2f}, strain {share_out_C:.2f}; "
              f"pair {a1} vs {a2}: S {S_ipt[0][0]:.4f} -> {S_ipt[3][4]:.4f} (4.2 K, 1 mV rms)", flush=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
