"""Compare the Quantum ESPRESSO (PBE) geometry of a heavy atom (Si) in graphene with MACE-MP-0 and the STEM data.

Usage:
    python compare_qe.py SiG.out [--scan QE_SiC_scan.csv] [--qc ../frametoforce/example_output/summary.json]

Inputs
    SiG.out        pw.x relax output (or any ASE-readable relaxed structure; Si must be the only Si atom)
    geometry.json  MACE-MP-0 reference (this folder)
    summary.json   STEM numbers from the QC loader (src/frametoforce)
    --scan         optional: rigid in-plane scan of the Si from QE_SiC_scan_Colab.ipynb (columns shift_A, E_eV)

Outputs (this folder)
    qe_vs_mace_vs_stem.json, qe_vs_mace_vs_stem.md, Fig_QE_MACE_STEM.png
"""
import argparse
import json
import os

import numpy as np

PX_A = 0.157
HBAR_MEV = 0.6582119569  # meV ps
AMU = 1.66053907e-27
EV = 1.602176634e-19
EELS_SI_MEV = 55.0          # in-plane Si mode, vibrational EELS (Hage et al. 2020)
HOFER_SIC_3D_A = (1.68, 0.07)  # measured Si-C bond from two-tilt STEM (Hofer et al. 2018)


def si_geometry(at):
    from ase.geometry import get_distances  # noqa: F401  (ASE needed)
    at.pbc = True
    sym = np.array(at.get_chemical_symbols())
    isi = int(np.where(sym == 'Si')[0][0])
    d = at.get_distances(isi, range(len(at)), mic=True)
    nn = np.argsort(d)[1:4]
    v = at.get_distances(isi, nn, mic=True, vector=True)
    far = np.argsort(d)[-max(10, len(at) // 3):]
    z0 = at.positions[far, 2].mean()
    return dict(natoms=len(at),
                dSiC_3D_A=float(d[nn].mean()),
                dSiC_projected_A=float(np.linalg.norm(v[:, :2], axis=1).mean()),
                Si_height_A=float(at.positions[isi, 2] - z0),
                NN_C_height_A=float(at.positions[nn, 2].mean() - z0))


def curvature(csv, mass_amu=28.0855, window=0.1):
    import pandas as pd
    r = pd.read_csv(csv)
    if 'mode' in r:
        r = r[r['mode'] == 'rigid']
    g = r[np.abs(r.shift_A) <= window + 1e-9]
    k = 2 * np.polyfit(g.shift_A, g.E_eV, 2)[0]
    w = np.sqrt(k * EV / 1e-20 / (mass_amu * AMU))           # rad/s
    return dict(k_eV_A2=float(k), hbar_omega_meV=float(1.054571817e-34 * w / EV * 1e3)), r


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('qe_out')
    ap.add_argument('--scan')
    ap.add_argument('--qc', default=os.path.join(here, '..', 'frametoforce', 'example_output', 'summary.json'))
    a = ap.parse_args()

    from ase.io import read
    qe = si_geometry(read(a.qe_out, index=-1))
    mace_raw = json.load(open(os.path.join(here, 'geometry.json')))
    mace = dict(natoms=mace_raw['natoms'], dSiC_3D_A=float(np.mean(mace_raw['dSiC_3D_A'])),
                dSiC_projected_A=float(np.mean(mace_raw['dSiC_projected_A'])),
                Si_height_A=mace_raw['Si_height_above_plane_A'], NN_C_height_A=mace_raw['NN_C_height_A'])
    mace_k, mace_scan = curvature(os.path.join(here, 'scan_SiC.csv'))
    mace.update(mace_k)

    stem = {}
    if os.path.exists(a.qc):
        s = json.load(open(a.qc))
        st = s.get('heavyC_proj_A_by_strict_site_frames_1_32', {}).get('SiC3', {}).get('all_sightings', {})
        al = s.get('heavyC_proj_A_by_site_frames_1_32', {}).get('SiC3', {}).get('all_sightings', {})
        stem = dict(SiC3_strict_median_A=st.get('median'), SiC3_strict_n=st.get('n'),
                    SiC3_all_median_A=al.get('median'), SiC3_all_n=al.get('n'))

    qe_scan = None
    if a.scan:
        qk, qe_scan = curvature(a.scan)
        qe.update(qk)

    res = dict(QE_PBE=qe, MACE_MP0=mace, STEM=stem,
               literature=dict(EELS_Si_inplane_meV=EELS_SI_MEV, Hofer2018_SiC_3D_A=HOFER_SIC_3D_A),
               diff_QE_minus_MACE={k: qe[k] - mace[k] for k in qe if k in mace and k != 'natoms'})
    json.dump(res, open(os.path.join(here, 'qe_vs_mace_vs_stem.json'), 'w'), indent=1)

    f = lambda x, n=3: '—' if x is None else f'{x:.{n}f}'
    rows = [('Si–C bond, 3-D (Å)', qe['dSiC_3D_A'], mace['dSiC_3D_A'], None, f'{HOFER_SIC_3D_A[0]} ± {HOFER_SIC_3D_A[1]} (Hofer 2018)'),
            ('Si–C seen from above (Å)', qe['dSiC_projected_A'], mace['dSiC_projected_A'],
             stem.get('SiC3_strict_median_A'), f"STEM: strict SiC3, n = {stem.get('SiC3_strict_n')}; all SiC3 {f(stem.get('SiC3_all_median_A'))}"),
            ('Si height above plane (Å)', qe['Si_height_A'], mace['Si_height_A'], None, ''),
            ('Nearest-C height (Å)', qe['NN_C_height_A'], mace['NN_C_height_A'], None, ''),
            ('Si in-plane curvature, rigid lattice (eV/Å²)', qe.get('k_eV_A2'), mace['k_eV_A2'], None, ''),
            ('Si in-plane mode ħω (meV)', qe.get('hbar_omega_meV'), mace['hbar_omega_meV'], None, f'{EELS_SI_MEV:.0f} (EELS, Hage 2020)')]
    md = ['| Quantity | QE (PBE) | MACE-MP-0 | STEM | Reference |', '|---|---|---|---|---|']
    md += [f'| {q} | {f(a_)} | {f(b)} | {f(c)} | {r} |' for q, a_, b, c, r in rows]
    md.append(f"\nSupercells: QE {qe['natoms']} atoms, MACE {mace['natoms']} atoms. STEM scale 0.157 Å/px.")
    open(os.path.join(here, 'qe_vs_mace_vs_stem.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ['3-D bond', 'projected', 'flat Si\n(MACE)']
    ax[0].bar(np.arange(2) - 0.2, [qe['dSiC_3D_A'], qe['dSiC_projected_A']], 0.4, label='QE (PBE)', color='#4C72B0')
    ax[0].bar(np.arange(3) + 0.2, [mace['dSiC_3D_A'], mace['dSiC_projected_A'], float(np.mean(mace_raw['dSiC_flat_A']))],
              0.4, label='MACE-MP-0', color='#DD8452')
    if stem.get('SiC3_strict_median_A'):
        ax[0].axhline(stem['SiC3_strict_median_A'], color='k', ls='--', lw=1.2,
                      label=f"STEM strict SiC3: {stem['SiC3_strict_median_A']:.3f} Å")
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(labels); ax[0].set_ylim(1.4, 1.9)
    ax[0].set_ylabel('Si–C distance (Å)'); ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_title('Si–C geometry: models vs image')
    e = mace_scan.E_eV - mace_scan.E_eV.min()
    ax[1].plot(mace_scan.shift_A, e, 'o-', color='#DD8452', label=f"MACE, ħω = {mace['hbar_omega_meV']:.0f} meV")
    if qe_scan is not None:
        ax[1].plot(qe_scan.shift_A, qe_scan.E_eV - qe_scan.E_eV.min(), 's-', color='#4C72B0',
                   label=f"QE, ħω = {qe['hbar_omega_meV']:.0f} meV")
    ax[1].set_xlabel('in-plane Si shift toward one C (Å), lattice frozen'); ax[1].set_ylabel('ΔE (eV)')
    ax[1].set_title(f'Si in-plane potential (EELS mode: {EELS_SI_MEV:.0f} meV)')
    ax[1].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(here, 'Fig_QE_MACE_STEM.png'), dpi=200)


if __name__ == '__main__':
    main()
