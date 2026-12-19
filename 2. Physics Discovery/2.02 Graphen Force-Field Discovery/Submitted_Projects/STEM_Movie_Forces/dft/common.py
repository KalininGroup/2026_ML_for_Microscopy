# Shared helpers for the QE / MACE comparison (also pasted into the Colab notebook)
import numpy as np
from ase.build import graphene
from ase.neighborlist import neighbor_list

A_PBE = 2.467   # graphene lattice constant (Å), PBE

def si_graphene(n=5, vac=24.0, h0=1.0):
    at = graphene(formula='C2', a=A_PBE, size=(n, n, 1), vacuum=vac / 2)
    at.pbc = True
    c = at.cell.sum(0)[:2] / 2
    i = int(np.argmin(np.linalg.norm(at.positions[:, :2] - c, axis=1)))
    sym = at.get_chemical_symbols(); sym[i] = 'Si'; at.set_chemical_symbols(sym)
    at.positions[i, 2] += h0                         # start buckled (Si above the sheet, +z)
    return at, i

def si_neighbours(at, si):
    i, j = neighbor_list('ij', at, 2.2)
    nb = sorted(set(j[i == si]) - {si}, key=lambda k: at.get_distance(si, k, mic=True))
    return [int(k) for k in nb[:3]]

def metrics(at, si):
    """Projected Si-C / C-C, Si height, 3-D Si-C, and projected first-ring C-C change (same definitions as the hackathon notebook)."""
    nb = si_neighbours(at, si)
    z0 = np.median(at.positions[:, 2])
    P = at.positions.copy(); P[:, 2] = 0
    flat = at.copy(); flat.positions = P
    i, j, D = neighbor_list('ijD', flat, 1.75)
    sym = np.array(at.get_chemical_symbols())
    cc = (sym[i] == 'C') & (sym[j] == 'C') & (i < j)
    mid = at.positions[i, :2] + D[:, :2] / 2
    # minimum-image distance of bond midpoints to Si in the plane
    frac = np.linalg.solve(at.cell[:2, :2].T, (mid - at.positions[si, :2]).T).T; frac -= np.round(frac)
    dsi = np.linalg.norm(frac @ at.cell[:2, :2], axis=1)
    L = np.linalg.norm(D[:, :2], axis=1)
    far = cc & (dsi > 4.0); ref = L[far].mean()
    ring1 = cc & (dsi > 1.0 * 1.42) & (dsi < 1.5 * 1.42 + 0.3)
    sic_proj = np.mean([np.linalg.norm(flat.get_distance(si, k, mic=True, vector=True)[:2]) for k in nb])
    sic_3d = np.mean([at.get_distance(si, k, mic=True) for k in nb])
    return dict(ratio_proj=float(sic_proj / ref), si_height=float(at.positions[si, 2] - z0), sic_3d=float(sic_3d),
                ring1_change_pct=float(100 * (L[ring1].mean() / ref - 1)), n_ring1=int(ring1.sum()), cc_ref=float(ref))

PSEUDO = {'C': 'C.pbe-n-kjpaw_psl.1.0.0.UPF', 'Si': 'Si.pbe-n-rrkjus_psl.1.0.0.UPF'}
ECUT, ECUTRHO, KPTS = 40, 320, (3, 3, 1)

def write_pw(fname, at, calc='scf', spin=False, extra_control=None):
    from ase.io import write
    control = dict(calculation=calc, prefix=fname.split('.')[0], pseudo_dir='./pseudo', outdir='./tmp', tprnfor=True)
    if calc == 'relax': control.update(forc_conv_thr=1e-3, etot_conv_thr=1e-5)
    control.update(extra_control or {})
    system = dict(ecutwfc=ECUT, ecutrho=ECUTRHO, occupations='smearing', smearing='mv', degauss=0.01)
    if spin: system['nspin'] = 2
    inp = dict(control=control, system=system, electrons=dict(conv_thr=1e-6, mixing_beta=0.3))
    if calc == 'relax': inp['ions'] = dict(ion_dynamics='bfgs')
    write(fname, at, format='espresso-in', input_data=inp, pseudopotentials=PSEUDO, kpts=KPTS)
    txt = open(fname).read().replace('&FCP\n/\n', '')       # older pw.x (apt build) does not know &FCP
    if calc != 'relax': txt = txt.replace('&IONS\n/\n', '').replace('&CELL\n/\n', '')
    open(fname, 'w').write(txt)
