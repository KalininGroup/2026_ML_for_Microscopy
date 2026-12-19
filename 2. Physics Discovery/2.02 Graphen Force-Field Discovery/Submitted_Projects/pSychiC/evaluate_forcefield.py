"""Standalone Evaluation Script for Challenge 2.2 Force Field (Team pSychiC forcefield).

Demonstrates and verifies both outputs of our physics-forward Si-graphene force field:
  1. Analytical 2-body & 3-body STEM interaction laws U(r) and F(r) = -dU/dr
     (Harmonic C-C, Morse Si-C, Stillinger-Weber angles; k_B T_eff = 0.3514 eV).
  2. Stage-2 Epoch-143 QE PBE+D3 Multi-Head MACE-FT neural potential evaluation:
       - Strict unseen QE PBE+D3 DFT holdout (data/dft_val_si_graphene.extxyz, n=5)
       - Independent 5x5 dilute supercell BFGS relaxations (C-C, Si-C3, Si-C4, 4-vac Si-Si)
       - Optional (--full): all 19 QE training slabs + pt_head Materials Project replay check

Usage:
  python evaluate_forcefield.py
  python evaluate_forcefield.py --full
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from ase import Atoms
from ase.build import graphene
from ase.io import read as ase_read
from ase.optimize import BFGS
from mace.calculators import MACECalculator


REPO_ROOT = Path(__file__).resolve().parent
MODEL_PATH = REPO_ROOT / "models" / "si_graphene_qe_multihead_ep143.model"

# Verified analytical parameters fitted across all 50 HAADF-STEM frames (k_B T_eff = 0.3514 eV)
ANALYTICAL_LAWS = {
    "C-C_Harmonic": {"k": 27.7635, "r0": 1.4085},
    "Si-C_all_Morse": {"De": 13.2305, "a": 0.3693, "r0": 1.5984},
    "Si-C3_Z3_Morse": {"De": 10.2073, "a": 0.4887, "r0": 1.5505},
    "SW_3Body": {
        "C-C-C": {"K_theta_eV": 23.0086, "theta0_deg": 118.92},
        "C-Si-C_all": {"K_theta_eV": 2.2683, "theta0_deg": 109.32},
    },
}


def u_harmonic(r: float, k: float, r0: float) -> tuple[float, float]:
    """Return U(r) [eV] and F(r) = -dU/dr [eV/A] for a harmonic bond."""
    dr = r - r0
    return 0.5 * k * dr * dr, -k * dr


def u_morse(r: float, De: float, a: float, r0: float) -> tuple[float, float]:
    """Return U(r) [eV] and F(r) = -dU/dr [eV/A] for a Morse bond."""
    e = np.exp(-a * (r - r0))
    u = De * (1.0 - e) ** 2
    f = -2.0 * De * a * e * (1.0 - e)
    return float(u), float(f)


def print_analytical_summary() -> None:
    print("=" * 76)
    print("1. ANALYTICAL STEM INTERACTION LAWS U(r) & F(r) = -dU/dr")
    print("=" * 76)
    cc = ANALYTICAL_LAWS["C-C_Harmonic"]
    sic = ANALYTICAL_LAWS["Si-C_all_Morse"]
    sic3 = ANALYTICAL_LAWS["Si-C3_Z3_Morse"]

    print(f"C-C  Harmonic   : r0={cc['r0']:.4f} A | apparent k={cc['k']:.2f} eV/A^2 (drift-free dyn k=43.2 eV/A^2)")
    print(f"Si-C Morse (all): r0={sic['r0']:.4f} A | De={sic['De']:.2f} eV | a={sic['a']:.4f} A^-1 | k_r0={2*sic['De']*sic['a']**2:.2f} eV/A^2")
    print(f"Si-C3 Morse     : r0={sic3['r0']:.4f} A | De={sic3['De']:.2f} eV | a={sic3['a']:.4f} A^-1 | k_r0={2*sic3['De']*sic3['a']**2:.2f} eV/A^2")
    print(
        f"SW 3-Body       : C-C-C theta0={ANALYTICAL_LAWS['SW_3Body']['C-C-C']['theta0_deg']:.2f} deg "
        f"(K={ANALYTICAL_LAWS['SW_3Body']['C-C-C']['K_theta_eV']:.2f} eV) | "
        f"C-Si-C theta0={ANALYTICAL_LAWS['SW_3Body']['C-Si-C_all']['theta0_deg']:.2f} deg "
        f"(K={ANALYTICAL_LAWS['SW_3Body']['C-Si-C_all']['K_theta_eV']:.2f} eV)"
    )
    print("\nSample U(r) & F(r) evaluations:")
    for label, fn, r0 in [
        ("C-C Harmonic  ", lambda r: u_harmonic(r, **cc), cc["r0"]),
        ("Si-C Morse all", lambda r: u_morse(r, **sic), sic["r0"]),
    ]:
        u_m, f_m = fn(r0 - 0.05)
        u_0, f_0 = fn(r0)
        u_p, f_p = fn(r0 + 0.10)
        print(
            f"  {label}: r0-0.05 -> U={u_m:6.3f} eV, F={f_m:+6.3f} eV/A | "
            f"r0 -> U={u_0:5.3f}, F={f_0:+5.3f} | "
            f"r0+0.10 -> U={u_p:6.3f} eV, F={f_p:+6.3f} eV/A"
        )


def eval_extxyz(atoms_list: list[Atoms], calc) -> dict:
    e_ref_tot, e_ml_tot, n_at, n_si = [], [], [], []
    f_c_d, f_c_m, f_si_d, f_si_m = [], [], [], []
    t0 = time.time()
    for at in atoms_list:
        a = at.copy()
        a.set_pbc([True, True, True])
        a.calc = calc
        e_ml = float(a.get_potential_energy())
        f_ml = np.asarray(a.get_forces(), dtype=np.float64)

        e_ref = float(at.info.get("REF_energy", at.info.get("energy")))
        f_ref = np.asarray(at.arrays.get("REF_forces", at.arrays.get("forces")), dtype=np.float64)

        e_ref_tot.append(e_ref)
        e_ml_tot.append(e_ml)
        n_at.append(len(a))
        syms = np.array(a.get_chemical_symbols())
        is_si = syms == "Si"
        n_si.append(int(np.sum(is_si)))

        f_c_d.append(f_ref[~is_si].ravel())
        f_c_m.append(f_ml[~is_si].ravel())
        if np.any(is_si):
            f_si_d.append(f_ref[is_si].ravel())
            f_si_m.append(f_ml[is_si].ravel())

    ms_per_struct = (time.time() - t0) / max(len(atoms_list), 1) * 1000.0
    fc_d = np.concatenate(f_c_d)
    fc_m = np.concatenate(f_c_m)
    fsi_d = np.concatenate(f_si_d) if f_si_d else np.array([])
    fsi_m = np.concatenate(f_si_m) if f_si_m else np.array([])
    fd_all = np.concatenate([fc_d, fsi_d])
    fm_all = np.concatenate([fc_m, fsi_m])

    e_diff = np.asarray(e_ref_tot) - np.asarray(e_ml_tot)
    n_at_arr = np.asarray(n_at, dtype=float)
    n_si_arr = np.asarray(n_si, dtype=float)
    X = np.column_stack([n_at_arr - n_si_arr, n_si_arr])
    coef, *_ = np.linalg.lstsq(X, e_diff, rcond=None)

    ed_pa = np.asarray(e_ref_tot) / n_at_arr
    em_pa = np.asarray(e_ml_tot) / n_at_arr

    return {
        "n_configs": len(atoms_list),
        "raw_e_rmse_mev_at": float(np.sqrt(np.mean((e_diff / n_at_arr) ** 2)) * 1000.0),
        "const_e_rmse_mev_at": float(np.sqrt(np.mean(((em_pa - em_pa.mean()) - (ed_pa - ed_pa.mean())) ** 2)) * 1000.0),
        "lin_e_rmse_mev_at": float(np.sqrt(np.mean(((e_diff - X @ coef) / n_at_arr) ** 2)) * 1000.0),
        "f_rmse_mev_a": float(np.sqrt(np.mean((fm_all - fd_all) ** 2)) * 1000.0),
        "f_mae_mev_a": float(np.mean(np.abs(fm_all - fd_all)) * 1000.0),
        "si_f_rmse_mev_a": float(np.sqrt(np.mean((fsi_m - fsi_d) ** 2)) * 1000.0) if len(fsi_d) else 0.0,
        "f_r2": float(1.0 - np.sum((fm_all - fd_all) ** 2) / max(np.sum((fd_all - fd_all.mean()) ** 2), 1e-12)),
        "ms_per_struct": float(ms_per_struct),
    }


def eval_5x5_supercells(calc) -> dict:
    """Relax 5x5 pristine, Si-C3, Si-C4, and 4-vacancy Si-Si dimer supercells."""
    base = graphene(formula="C2", a=2.46, size=(5, 5, 1), vacuum=7.5)
    base.set_pbc([True, True, True])
    pos = base.get_positions()
    idx_c = int(np.argmin(np.linalg.norm(pos[:, :2] - np.mean(pos[:, :2], axis=0), axis=1)))
    d0 = base.get_distances(idx_c, np.arange(len(base)), mic=True)
    d0[idx_c] = 1e9
    nbr3 = np.argsort(d0)[:3]
    idx_n1 = int(nbr3[0])

    # Pristine C-C equilibrium bond & quadratic stiffness
    a_cc = base.copy()
    a_cc.calc = calc
    BFGS(a_cc, logfile=None).run(fmax=0.015, steps=40)
    scales = np.array([0.985, 0.9925, 1.000, 1.0075, 1.015])
    es, rs = [], []
    for s in scales:
        ac = a_cc.copy()
        cell = ac.get_cell().copy()
        cell[0, :2] *= s
        cell[1, :2] *= s
        ac.set_cell(cell, scale_atoms=True)
        ac.calc = calc
        es.append(float(ac.get_potential_energy()))
        d = np.sort(ac.get_all_distances(mic=True)[0])[1:4]
        rs.append(float(np.mean(d)))
    c2, c1, _ = np.polyfit(np.asarray(rs), np.asarray(es) / (3 * len(a_cc) // 2), 2)
    cc_r0 = float(-c1 / (2.0 * c2))
    cc_k = float(2.0 * c2)

    def relax_si(at: Atoms, k_nbr: int) -> tuple[float, float, float]:
        a = at.copy()
        a.calc = calc
        BFGS(a, logfile=None).run(fmax=0.02, steps=60)
        si_idx = [i for i, s in enumerate(a.get_chemical_symbols()) if s == "Si"][0]
        p = a.get_positions()
        d3 = a.get_distances(si_idx, np.arange(len(a)), mic=True)
        d3[si_idx] = 1e9
        nbrs = np.argsort(d3)[:k_nbr]
        a2 = a.copy()
        a2.positions[:, 2] = 0.0
        d2 = a2.get_distances(si_idx, nbrs, mic=True)
        dz = float(abs(p[si_idx, 2] - np.mean(p[nbrs, 2])))
        return float(np.mean(d3[nbrs])), float(np.mean(d2)), dz

    si_c3 = base.copy()
    syms = si_c3.get_chemical_symbols()
    syms[idx_c] = "Si"
    si_c3.set_chemical_symbols(syms)
    si_c3.positions[idx_c, 2] += 0.85
    c3_3d, c3_2d, c3_dz = relax_si(si_c3, 3)

    mid4 = 0.5 * (base.positions[idx_c] + base.positions[idx_n1])
    si_c4 = base[[k for k in range(len(base)) if k not in (idx_c, idx_n1)]].copy()
    si_c4.append(Atoms("Si", positions=[mid4])[0])
    si_c4.set_pbc([True, True, True])
    _, c4_2d, c4_dz = relax_si(si_c4, 4)

    hole_drop = {idx_c, int(nbr3[0]), int(nbr3[1]), int(nbr3[2])}
    si_si = base[[k for k in range(len(base)) if k not in hole_drop]].copy()
    axis_u = base.positions[idx_n1, :2] - base.positions[idx_c, :2]
    axis_u /= np.linalg.norm(axis_u)
    chole = np.mean(base.positions[list(hole_drop), :2], axis=0)
    z0 = float(base.positions[0, 2])
    si_si.append(Atoms("Si", positions=[[chole[0] - 1.05 * axis_u[0], chole[1] - 1.05 * axis_u[1], z0 + 0.30]])[0])
    si_si.append(Atoms("Si", positions=[[chole[0] + 1.05 * axis_u[0], chole[1] + 1.05 * axis_u[1], z0 - 0.30]])[0])
    si_si.set_pbc([True, True, True])
    si_si.calc = calc
    BFGS(si_si, logfile=None).run(fmax=0.025, steps=60)
    si_idxs = [i for i, s in enumerate(si_si.get_chemical_symbols()) if s == "Si"]
    a2_ss = si_si.copy()
    a2_ss.positions[:, 2] = 0.0
    sisi_2d = float(a2_ss.get_distance(si_idxs[0], si_idxs[1], mic=True))

    return {
        "cc_r0_ang": cc_r0,
        "cc_k_ev_a2": cc_k,
        "si_c3_d3d_ang": c3_3d,
        "si_c3_d2d_ang": c3_2d,
        "si_c3_dz_ang": c3_dz,
        "si_c4_d2d_ang": c4_2d,
        "sisi_4vac_d2d_ang": sisi_2d,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Challenge 2.2 Graphene Force Field (Ep 143).")
    parser.add_argument("--full", action="store_true", help="Also evaluate 19 train slabs and pt_head replay set.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print_analytical_summary()

    print("\n" + "=" * 76)
    print(f"2. QE-DFT MACE-FT (STAGE-2 EPOCH 143) EVALUATION [device={args.device}]")
    print("=" * 76)
    calc = MACECalculator(model_paths=str(MODEL_PATH), device=args.device, default_dtype="float32", head="Default")

    val_atoms = ase_read(str(REPO_ROOT / "data" / "dft_val_si_graphene.extxyz"), index=":")
    m_val = eval_extxyz(val_atoms, calc)
    print(
        f"Unseen QE PBE+D3 Holdout (n={m_val['n_configs']} slabs):\n"
        f"  All-Atom Force RMSE = {m_val['f_rmse_mev_a']:.1f} meV/A (MAE {m_val['f_mae_mev_a']:.1f}, R^2={m_val['f_r2']:.4f})\n"
        f"  Si-Atom  Force RMSE = {m_val['si_f_rmse_mev_a']:.1f} meV/A\n"
        f"  Raw Energy RMSE     = {m_val['raw_e_rmse_mev_at']:.1f} meV/atom\n"
        f"  Lin-Shifted E RMSE  = {m_val['lin_e_rmse_mev_at']:.1f} meV/atom (speed: {m_val['ms_per_struct']:.1f} ms/frame)"
    )

    if args.full:
        train_atoms = ase_read(str(REPO_ROOT / "data" / "dft_train_si_graphene.extxyz"), index=":")
        m_tr = eval_extxyz(train_atoms, calc)
        print(
            f"\nQE Training Set (n={m_tr['n_configs']} slabs):\n"
            f"  Force RMSE = {m_tr['f_rmse_mev_a']:.1f} meV/A (Si {m_tr['si_f_rmse_mev_a']:.1f}) | Raw E = {m_tr['raw_e_rmse_mev_at']:.1f} meV/at"
        )
        calc_pt = MACECalculator(model_paths=str(MODEL_PATH), device=args.device, default_dtype="float32", head="pt_head")
        pt_atoms = ase_read(str(REPO_ROOT / "data" / "pt_replay.extxyz"), index=":")
        m_pt = eval_extxyz(pt_atoms, calc_pt)
        print(
            f"pt_head Replay Retention (n={m_pt['n_configs']} frames):\n"
            f"  Force RMSE = {m_pt['f_rmse_mev_a']:.1f} meV/A | Lin-E = {m_pt['lin_e_rmse_mev_at']:.1f} meV/at"
        )

    print("\n" + "=" * 76)
    print("3. 5x5 DILUTE SUPERCELL RELAXATIONS vs. CALIBRATED STEM RULER")
    print("=" * 76)
    g5 = eval_5x5_supercells(calc)
    print(f"  Pristine C-C       : r0 = {g5['cc_r0_ang']:.4f} A  | k_CC = {g5['cc_k_ev_a2']:.2f} eV/A^2  (STEM: 1.415 A, 43.2 eV/A^2)")
    print(f"  3-Fold Si-C3       : r3D = {g5['si_c3_d3d_ang']:.4f} A | dz = {g5['si_c3_dz_ang']:.4f} A | d2D = {g5['si_c3_d2d_ang']:.4f} A (PBE: 1.613 A)")
    print(f"  4-Fold Si-C4       : d2D = {g5['si_c4_d2d_ang']:.4f} A")
    print(f"  4-Vac Si-Si Dimer  : d2D = {g5['sisi_4vac_d2d_ang']:.4f} A  (STEM dimers: 1.92 A)")


if __name__ == "__main__":
    main()
