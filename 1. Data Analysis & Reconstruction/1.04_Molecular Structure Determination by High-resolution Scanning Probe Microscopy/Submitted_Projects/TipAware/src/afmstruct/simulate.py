"""From a SMILES to a simulated Δf stack: RDKit → xTB (gas phase) → ppafm (Lennard-Jones, CO tip).

Approximations (documented, not hidden): gas-phase geometry without substrate; the molecule is oriented with the mean
plane of its heavy atoms at z = 0; uncharged tip; oscillation amplitude as a parameter.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

BIN = Path(os.environ.get("AFM_ENV_BIN", str(Path.home() / "miniconda3/envs/afm/bin")))


def _run(cmd, cwd, threads, log):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               PATH=f"{BIN}:{os.environ['PATH']}")
    with open(Path(cwd) / log, "w") as f:
        subprocess.run(["nice", "-n", "19", *cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def embed(smiles: str, seed: int):
    """Confórmero 3D inicial (ETKDG + MMFF). Devuelve (símbolos, coordenadas en Å)."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise RuntimeError("RDKit no pudo generar el confórmero")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    return [a.GetSymbol() for a in mol.GetAtoms()], mol.GetConformer().GetPositions()


def write_xyz(path, symbols, xyz, comment="", charges=None):
    """XYZ; con `charges` añade una quinta columna (carga parcial en e), que ppafm usa para la electrostática."""
    q = [""] * len(symbols) if charges is None else [f" {c:.5f}" for c in charges]
    Path(path).write_text(f"{len(symbols)}\n{comment}\n" + "\n".join(
        f"{s} {x:.6f} {y:.6f} {z:.6f}{c}" for s, (x, y, z), c in zip(symbols, xyz, q)) + "\n")


def xtb_charges(workdir) -> np.ndarray:
    """Cargas parciales de la optimización xTB (archivo `charges`, una por átomo, en e)."""
    return np.loadtxt(Path(workdir) / "charges")


def read_xyz(path):
    L = Path(path).read_text().split("\n")
    n = int(L[0])
    rows = [l.split() for l in L[2:2 + n]]
    return [r[0] for r in rows], np.array([r[1:4] for r in rows], float)


def xtb_optimize(symbols, xyz, workdir, threads: int, method="--gfn 2"):
    """Optimización GFN2-xTB en fase gas. Devuelve (coordenadas, energía en Eh)."""
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    write_xyz(workdir / "inicio.xyz", symbols, xyz)
    _run(["xtb", "inicio.xyz", "--opt", *method.split()], workdir, threads, "xtb.log")
    log = (workdir / "xtb.log").read_text(errors="ignore")
    if "GEOMETRY OPTIMIZATION CONVERGED" not in log:
        raise RuntimeError(f"xTB no convergió: {workdir}/xtb.log")
    e = float(log.split("TOTAL ENERGY")[-1].split()[0])
    return read_xyz(workdir / "xtbopt.xyz")[1], e


def orient(symbols, xyz, face: str = "arriba"):
    """Plano medio de los átomos pesados en z = 0, centrado en el origen. `face` elige qué cara mira a +z.

    «arriba» = la cara donde queda el átomo más alejado del plano (convención arbitraria pero reproducible);
    «abajo» = la otra, obtenida por un giro de 180° alrededor del eje x (rotación propia: misma mano).
    """
    heavy = np.array([s != "H" for s in symbols])
    c = xyz[heavy].mean(0)
    _, _, vt = np.linalg.svd(xyz[heavy] - c)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1
    y = (xyz - c) @ vt.T
    if y[np.argmax(np.abs(y[:, 2])), 2] < 0:
        y = y * np.array([1, -1, -1])
    if face == "abajo":
        y = y * np.array([1, -1, -1])
    return y


@dataclass
class SimStack:
    df_Hz: np.ndarray        # (nz, ny, nx), z creciente = punta más lejos
    z_A: np.ndarray          # altura de la sonda sobre el plano medio de la molécula
    dx_A: float
    amplitude_A: float
    planarity_rms_A: float
    planarity_max_A: float


def run_ppafm(symbols, xyz, workdir, p: dict, threads: int) -> dict[float, SimStack]:
    """Barrido relajado con ppafm (CLI) y Δf para cada amplitud. `xyz` ya orientado (plano en z = 0)."""
    from ppafm import io as pio
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    heavy = np.array([s != "H" for s in symbols])
    m = p["margen_A"]
    lo, hi = xyz[:, :2].min(0) - m, xyz[:, :2].max(0) + m
    size = hi - lo
    shifted = xyz - np.array([lo[0], lo[1], 0.0])
    write_xyz(workdir / "mol.xyz", symbols, shifted)
    z0, z1 = p["z_barrido_A"]
    (workdir / "params.ini").write_text("\n".join([
        f"probeType {p['probeType']}", f"charge {p['charge']}", f"klat {p['klat_N_m']}", f"krad {p['krad_N_m']}",
        "r0Probe " + " ".join(map(str, p["r0Probe_A"])), "PBC False",
        f"gridA {size[0]:.4f} 0.0 0.0", f"gridB 0.0 {size[1]:.4f} 0.0", f"gridC 0.0 0.0 {z1 + 4.0:.4f}",
        "gridO 0.0 0.0 -4.0", f"scanMin 0.0 0.0 {z0}", f"scanMax {size[0]:.4f} {size[1]:.4f} {z1}",
        f"scanStep {p['paso_xy_A']} {p['paso_xy_A']} {p['paso_z_A']}", f"kCantilever {p['kCantilever_N_m']}",
        f"f0Cantilever {p['f0_Hz']}", "Amplitude 1.0"]) + "\n")
    k, q, amps = p["klat_N_m"], p["charge"], p["amplitudes_A"]
    _run(["ppafm-generate-ljff", "-i", "mol.xyz"], workdir, threads, "ljff.log")
    _run(["ppafm-relaxed-scan", "-k", str(k), "-q", str(q)], workdir, threads, "scan.log")
    _run(["ppafm-plot-results", "-k", str(k), "-q", str(q), "--arange", str(min(amps)), str(max(amps)), str(len(amps)),
          "--df", "--save_df"], workdir, threads, "plot.log")
    out = {}
    for a in amps:
        f = workdir / f"Q{q:.2f}K{k:.2f}" / f"Amp{a:.2f}" / "df.xsf"
        F, lvec, _, _ = pio.loadXSFData(str(f))
        df = np.transpose(F, (2, 1, 0))      # loadXSFData devuelve (nx, ny, nz) en ppafm 0.4.1 (comprobado en la revisión)
        z = lvec[0][2] + np.arange(df.shape[0]) * p["paso_z_A"]   # altura nominal de la sonda sin relajar
        hz = xyz[heavy][:, 2]
        out[a] = SimStack(df_Hz=df, z_A=z, dx_A=p["paso_xy_A"], amplitude_A=a,
                          planarity_rms_A=float(np.sqrt((hz ** 2).mean())), planarity_max_A=float(np.abs(hz).max()))
    return out


def run_ppafm_grid(symbols, xyz, charges, workdir, p: dict, combos, threads: int, box=None) -> dict:
    """Como `run_ppafm`, pero para varias combinaciones (rigidez lateral, carga de la punta).

    Con carga de punta distinta de cero se añade el campo electrostático de cargas puntuales (las de xTB).
    Devuelve ({(klat, carga, amplitud): SimStack}, origen_xy). Los campos de fuerza se generan una sola vez.
    `box` = (lo_xy, hi_xy) fija la caja lateral; sirve para simular variantes de una molécula en el mismo marco.
    """
    from ppafm import io as pio
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    heavy = np.array([s != "H" for s in symbols])
    m = p["margen_A"]
    lo, hi = (xyz[:, :2].min(0) - m, xyz[:, :2].max(0) + m) if box is None else (np.asarray(box[0], float), np.asarray(box[1], float))
    size = hi - lo
    write_xyz(workdir / "mol.xyz", symbols, xyz - np.array([lo[0], lo[1], 0.0]), charges=charges)
    z0, z1 = p["z_barrido_A"]
    (workdir / "params.ini").write_text("\n".join([
        f"probeType {p['probeType']}", "charge 0.0", f"klat {p['klat_N_m']}", f"krad {p['krad_N_m']}",
        "r0Probe " + " ".join(map(str, p["r0Probe_A"])), "PBC False",
        f"gridA {size[0]:.4f} 0.0 0.0", f"gridB 0.0 {size[1]:.4f} 0.0", f"gridC 0.0 0.0 {z1 + 4.0:.4f}",
        "gridO 0.0 0.0 -4.0", f"scanMin 0.0 0.0 {z0}", f"scanMax {size[0]:.4f} {size[1]:.4f} {z1}",
        f"scanStep {p['paso_xy_A']} {p['paso_xy_A']} {p['paso_z_A']}", f"kCantilever {p['kCantilever_N_m']}",
        f"f0Cantilever {p['f0_Hz']}", "Amplitude 1.0"]) + "\n")
    amps = p["amplitudes_A"]
    _run(["ppafm-generate-ljff", "-i", "mol.xyz"], workdir, threads, "ljff.log")
    if any(q != 0 for _, q in combos):
        _run(["ppafm-generate-elff-point-charges", "-i", "mol.xyz", "--tip", "s"], workdir, threads, "elff.log")
    out = {}
    hz = xyz[heavy][:, 2]
    for k, q in combos:
        _run(["ppafm-relaxed-scan", "-k", str(k), "-q", str(q)], workdir, threads, f"scan_k{k}_q{q}.log")
        _run(["ppafm-plot-results", "-k", str(k), "-q", str(q), "--arange", str(min(amps)), str(max(amps)),
              str(len(amps)), "--df", "--save_df"], workdir, threads, f"plot_k{k}_q{q}.log")
        for a in amps:
            F, lvec, _, _ = pio.loadXSFData(str(workdir / f"Q{q:.2f}K{k:.2f}" / f"Amp{a:.2f}" / "df.xsf"))
            df = np.transpose(F, (2, 1, 0))
            z = lvec[0][2] + np.arange(df.shape[0]) * p["paso_z_A"]
            out[(k, q, a)] = SimStack(df_Hz=df, z_A=z, dx_A=p["paso_xy_A"], amplitude_A=a,
                                      planarity_rms_A=float(np.sqrt((hz ** 2).mean())),
                                      planarity_max_A=float(np.abs(hz).max()))
    return out, lo


def substitute(smiles_with_dummies: str, site: int, group_smiles: str) -> str:
    """Sustituye el comodín número `site` (orden de aparición en el SMILES) por un grupo; los demás pasan a H.

    `group_smiles`: el primer átomo es el que se une al anillo; "[H]" deja hidrógeno.
    """
    mol = Chem.MolFromSmiles(smiles_with_dummies)
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    rw = Chem.RWMol(mol)
    if group_smiles != "[H]":
        anchor = rw.GetAtomWithIdx(dummies[site]).GetNeighbors()[0].GetIdx()
        frag = Chem.MolFromSmiles(group_smiles)
        n0 = rw.GetNumAtoms()
        rw = Chem.RWMol(Chem.CombineMols(rw.GetMol(), frag))
        rw.AddBond(anchor, n0, Chem.BondType.SINGLE)
    for d in sorted(dummies, reverse=True):
        rw.RemoveAtom(d)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(out)


def align_to_reference(symbols, xyz, smiles, ref_symbols, ref_xyz, ref_smiles):
    """Superpone una variante sobre la referencia usando el esqueleto común de átomos pesados (Kabsch).

    Devuelve (xyz alineado, rmsd del esqueleto en Å, índice en la variante de cada átomo pesado de la referencia).
    El orden de átomos es el de `Chem.AddHs(Chem.MolFromSmiles(smiles))`, el mismo que usa `embed`.
    """
    ref = Chem.MolFromSmiles(ref_smiles); var = Chem.MolFromSmiles(smiles)
    match = var.GetSubstructMatch(ref)
    if not match:
        raise ValueError("la variante no contiene el esqueleto de la referencia")
    P, Q = xyz[list(match)], ref_xyz[:ref.GetNumAtoms()]
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    out = (xyz - pc) @ R + qc
    return out, float(np.sqrt(((out[list(match)] - Q) ** 2).sum(1).mean())), np.array(match)


def embed_on_core(smiles: str, ref_smiles: str, ref_xyz: np.ndarray, seed: int):
    """Confórmero 3D de una variante con el esqueleto colocado sobre las coordenadas de la referencia.

    Sirve para que todas las variantes partan de la MISMA conformación del núcleo (mismo plegamiento de los
    anillos saturados, misma orientación del resto de grupos) y la optimización posterior no caiga en otro
    confórmero. `ref_xyz`: coordenadas de la referencia en el orden de `Chem.AddHs(Chem.MolFromSmiles(ref_smiles))`.
    """
    core = Chem.MolFromSmiles(ref_smiles)
    conf = Chem.Conformer(core.GetNumAtoms())
    for i in range(core.GetNumAtoms()):
        conf.SetAtomPosition(i, [float(v) for v in ref_xyz[i]])
    core.AddConformer(conf)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.ConstrainedEmbed(mol, core, randomseed=seed)
    return [a.GetSymbol() for a in mol.GetAtoms()], mol.GetConformer().GetPositions()


def core_handedness(ref_smiles: str, xyz: np.ndarray, match=None) -> tuple:
    """Signo del volumen orientado en cada carbono sp3 de anillo con tres vecinos pesados del esqueleto.

    Identifica el enantiómero sin depender de las prioridades CIP (que pueden cambiar con el sustituyente).
    `xyz` en el orden de la molécula; `match[i]` = índice en esa molécula del átomo i del esqueleto de referencia
    (None si la molécula es la propia referencia).
    """
    ref = Chem.MolFromSmiles(ref_smiles)
    idx = (lambda i: i) if match is None else (lambda i: int(match[i]))
    out = []
    for a in ref.GetAtoms():
        if a.GetSymbol() == "C" and a.IsInRing() and a.GetHybridization() == Chem.HybridizationType.SP3 and a.GetDegree() == 3:
            n = sorted(b.GetIdx() for b in a.GetNeighbors())
            p0 = xyz[idx(a.GetIdx())]
            out.append(int(np.sign(np.linalg.det(np.array([xyz[idx(j)] - p0 for j in n])))))
    return tuple(out)


def embed_same_enantiomer(smiles: str, ref_smiles: str, ref_xyz: np.ndarray, seed: int, on_core: bool = True):
    """Confórmero de una variante con la MISMA mano que la referencia en los estereocentros del esqueleto.

    El SMILES del artículo no fija el estereocentro del CH sp3; sin esto, cada variante cae al azar en un
    enantiómero (hallazgo de la revisión del 2026-12-16). Se enumeran los estereoisómeros y se toma el que
    coincide con la referencia. `on_core=True` construye sobre las coordenadas de la referencia;
    `on_core=False` genera un confórmero independiente (otra semilla) del mismo enantiómero.
    Devuelve (smiles isomérico, símbolos, xyz).
    """
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers
    target = core_handedness(ref_smiles, ref_xyz)
    core = Chem.MolFromSmiles(ref_smiles)
    for iso in EnumerateStereoisomers(Chem.MolFromSmiles(smiles)):
        iso_smi = Chem.MolToSmiles(iso)
        try:
            s, x = embed_on_core(iso_smi, ref_smiles, ref_xyz, seed) if on_core else embed(iso_smi, seed)
        except Exception:
            continue
        match = Chem.MolFromSmiles(iso_smi).GetSubstructMatch(core)
        if match and core_handedness(ref_smiles, x, match) == target:
            return iso_smi, s, x
    raise RuntimeError(f"ningún estereoisómero de {smiles} reproduce la mano de la referencia")
