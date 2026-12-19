"""Generate Quantum ESPRESSO (pw.x) single-point SCF inputs for strained Si-graphene motifs.

Targets the #1 bottleneck identified in our hackathon analysis: fresh DFT energies
and forces on strained Stone-Wales Si-5775 rings and nanopore-edge Si-C2 sites
(plus Si-C3, Si-C4, 4-vac Si-Si dimer, pristine graphene, and isolated C/Si E0s).

Outputs inside qe_roar_dft/:
  - inputs/*.in (26 total SCF input files)
  - manifest.txt (job list for Slurm array)
  - metadata.json (motif tags & geometry summary)
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms

QE_DIR = Path(__file__).resolve().parent
ROOT_DIR = QE_DIR.parent
TRAILS_SRC = ROOT_DIR / "TRAILS" / "src"
sys.path.insert(0, str(TRAILS_SRC))

from trails_utils import SEED, set_seed


PSEUDO_MAP = {
    "C": ("12.011", "C.pbe-n-kjpaw_psl.1.0.0.UPF"),
    "Si": ("28.085", "Si.pbe-n-kjpaw_psl.1.0.0.UPF"),
}


def load_six_motifs_fn():
    spec = importlib.util.spec_from_file_location("t02_mod", TRAILS_SRC / "02_rich_motif_3d_md_library.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.build_six_motifs


def perturb_slab(
    tmpl: Atoms,
    rng: np.random.Generator,
    strain_xy: tuple[float, float] = (1.0, 1.0),
    rattle_all: float = 0.04,
    rattle_si_shell: float = 0.08,
    override_si_dz: float | None = None,
) -> Atoms:
    a = tmpl.copy()
    # Expand z vacuum to 18.0 A centered at z = 9.0 A for QE assume_isolated = '2D'
    cell = a.get_cell().copy()
    cell[0, :2] *= strain_xy[0]
    cell[1, :2] *= strain_xy[1]
    cell[2, :] = [0.0, 0.0, 18.0]
    a.set_cell(cell, scale_atoms=True)
    a.set_pbc([True, True, True])

    syms = a.get_chemical_symbols()
    pos = a.get_positions()
    c_idxs = [i for i, s in enumerate(syms) if s == "C"]
    si_idxs = [i for i, s in enumerate(syms) if s == "Si"]

    # Recenter C sheet around z = 9.0 A
    z_med = float(np.median(pos[c_idxs, 2]))
    pos[:, 2] += 9.0 - z_med

    if override_si_dz is not None and len(si_idxs) == 1:
        pos[si_idxs[0], 2] = 9.0 + override_si_dz

    # Global thermal-like 3D perturbation
    pos += rng.normal(0.0, rattle_all, size=pos.shape)

    # Extra local perturbation around Si + nearest neighbors to enrich force labels
    if si_idxs and rattle_si_shell > 0:
        a.set_positions(pos)
        for si_i in si_idxs:
            d = a.get_distances(si_i, np.arange(len(a)), mic=True)
            shell = np.where(d <= 2.35)[0]
            pos[shell] += rng.normal(0.0, rattle_si_shell, size=(len(shell), 3))

    a.set_positions(pos)
    a.wrap()
    return a


def format_qe_scf_input(
    job_name: str,
    atoms: Atoms,
    is_isolated_atom: bool = False,
    spin_polarized: bool = True,
) -> str:
    syms = atoms.get_chemical_symbols()
    species_order = []
    for sp in ("C", "Si"):
        if sp in syms:
            species_order.append(sp)

    ntyp = len(species_order)
    nat = len(atoms)
    nspin_val = 2 if spin_polarized else 1

    lines = [
        "&CONTROL",
        "  calculation   = 'scf'",
        f"  prefix        = '{job_name}'",
        "  pseudo_dir    = '../pseudos'",
        f"  outdir        = './tmp_{job_name}'",
        "  tprnfor       = .true.",
        "  tstress       = .true.",
        "  verbosity     = 'low'",
        "  disk_io       = 'none'",
        "/",
        "&SYSTEM",
        "  ibrav         = 0",
        f"  nat           = {nat}",
        f"  ntyp          = {ntyp}",
        "  ecutwfc       = 50.0",
        "  ecutrho       = 400.0",
        "  occupations   = 'smearing'",
        "  smearing      = 'mv'",
        f"  degauss       = {'0.002' if is_isolated_atom else '0.01'}",
        f"  nspin         = {nspin_val}",
    ]
    if spin_polarized:
        for idx_s, sp in enumerate(species_order, start=1):
            mag = 0.5 if (sp == "Si" or is_isolated_atom) else 0.05
            lines.append(f"  starting_magnetization({idx_s}) = {mag:.2f}")

    if not is_isolated_atom:
        lines.extend([
            "  vdw_corr      = 'dft-d3'",
            "  dftd3_version = 4",
            "  assume_isolated = '2D'",
        ])

    lines.extend([
        "/",
        "&ELECTRONS",
        "  electron_maxstep = 150",
        "  conv_thr         = 1.0d-7",
        "  mixing_mode      = 'local-TF'",
        "  mixing_beta      = 0.35",
        "  diagonalization  = 'david'",
        "/",
        "ATOMIC_SPECIES",
    ])
    for sp in species_order:
        mass, upf = PSEUDO_MAP[sp]
        lines.append(f"  {sp:<3s} {mass:>8s}  {upf}")

    cell = atoms.get_cell()
    lines.append("CELL_PARAMETERS angstrom")
    for row in cell:
        lines.append(f"  {row[0]:15.9f}  {row[1]:15.9f}  {row[2]:15.9f}")

    lines.append("ATOMIC_POSITIONS angstrom")
    for sp, xyz in zip(syms, atoms.get_positions()):
        lines.append(f"  {sp:<3s} {xyz[0]:15.9f}  {xyz[1]:15.9f}  {xyz[2]:15.9f}")

    if is_isolated_atom:
        lines.append("K_POINTS gamma")
    else:
        lines.append("K_POINTS automatic")
        lines.append("  2 2 1  0 0 0")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    rng = set_seed(SEED)
    inputs_dir = QE_DIR / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    (QE_DIR / "outputs").mkdir(parents=True, exist_ok=True)

    build_six_motifs = load_six_motifs_fn()
    motifs = build_six_motifs()

    specs = []

    # 1. Priority #1: 8 strained & distorted Stone-Wales Si-5775 5-7 ring configs
    strains_8 = [(0.975, 0.975), (0.99, 1.01), (1.00, 1.00), (1.01, 0.99), (1.02, 1.02), (1.03, 0.985), (0.98, 1.025), (1.015, 1.015)]
    for i, st in enumerate(strains_8, 1):
        at = perturb_slab(motifs["si_5775"], rng, strain_xy=st, rattle_all=0.045, rattle_si_shell=0.095)
        specs.append((f"si5775_{i:02d}", "si_5775", at, False, True))

    # 2. Priority #2: 8 strained & buckled nanopore-edge Si-C2 configs
    dz_edge = [0.25, 0.40, 0.55, 0.70, 0.85, 0.35, 0.65, 0.90]
    for i, dz_e in enumerate(dz_edge, 1):
        st = strains_8[i - 1]
        at = perturb_slab(motifs["si_c2_pore"], rng, strain_xy=st, rattle_all=0.040, rattle_si_shell=0.090, override_si_dz=dz_e)
        specs.append((f"sic2_pore_{i:02d}", "si_c2_pore", at, False, True))

    # 3. Reference Si-C3 (3), Si-C4 (2), 4-vac Si-Si dimer (2), Pristine (1)
    for i, dz3 in enumerate([0.60, 0.88, 1.12], 1):
        at = perturb_slab(motifs["si_c3"], rng, strain_xy=(1.0 + 0.01 * (i - 2), 1.0), rattle_all=0.035, rattle_si_shell=0.070, override_si_dz=dz3)
        specs.append((f"sic3_{i:02d}", "si_c3", at, False, True))

    for i, sc in enumerate([0.985, 1.015], 1):
        at = perturb_slab(motifs["si_c4"], rng, strain_xy=(sc, sc), rattle_all=0.035, rattle_si_shell=0.070)
        specs.append((f"sic4_{i:02d}", "si_c4", at, False, False))

    for i, sc in enumerate([0.99, 1.015], 1):
        at = perturb_slab(motifs["si_si_dimer"], rng, strain_xy=(sc, 1.0), rattle_all=0.035, rattle_si_shell=0.080)
        specs.append((f"sisi_dimer_{i:02d}", "si_si_dimer", at, False, True))

    at_pr = perturb_slab(motifs["pristine"], rng, strain_xy=(1.0, 1.0), rattle_all=0.035, rattle_si_shell=0.0)
    specs.append(("pristine_01", "pristine", at_pr, False, False))

    # 4. Isolated C & Si reference atoms (for exact DFT E0s)
    for sym in ("C", "Si"):
        box = Atoms(sym, positions=[[7.5, 7.5, 7.5]], cell=[15.0, 15.0, 15.0], pbc=[True, True, True])
        specs.append((f"atom_{sym}", f"isolated_{sym}", box, True, True))

    manifest_lines = []
    meta = []
    for name, motif, at, is_iso, nspin in specs:
        txt = format_qe_scf_input(name, at, is_isolated_atom=is_iso, spin_polarized=nspin)
        with open(inputs_dir / f"{name}.in", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(txt)
        manifest_lines.append(name)
        meta.append({
            "job_name": name,
            "motif": motif,
            "n_atoms": len(at),
            "formula": at.get_chemical_formula(),
            "spin_polarized": nspin,
            "isolated_atom": is_iso,
        })

    with open(QE_DIR / "manifest.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(manifest_lines) + "\n")
    with open(QE_DIR / "metadata.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(meta, indent=2) + "\n")
    print(f"Generated {len(specs)} QE SCF inputs in {inputs_dir} and wrote manifest.txt.")


if __name__ == "__main__":
    main()
