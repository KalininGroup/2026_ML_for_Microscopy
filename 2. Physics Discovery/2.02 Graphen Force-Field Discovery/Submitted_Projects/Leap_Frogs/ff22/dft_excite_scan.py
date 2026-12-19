"""Does electronic excitation lower the energy needed to pull a C out of graphene? Static CP2K PBE scan (no MD).
The kicked atom of the threshold runs (pristine: centre C; si_nb: C neighbour of the 3-fold Si in Si_sub3, same choice
as dft_threshold.py) is moved along +z by d, the rest stays fixed. Same level of theory as dft_spin_scan.py (PBE,
DZVP-MOLOPT-SR-GTH, 400 Ry, Gamma point, spin-restricted, diagonalisation + Fermi-Dirac smearing).
Electronic states (env STATE):
  gs      ground state, T_el = 500 K (reference, as all our DFT runs)
  hot5k   hot electrons, T_el = 5000 K   (a dense electron-hole gas after the beam has excited the sheet)
  hot10k  hot electrons, T_el = 10000 K
  cat2    two electrons removed (CHARGE +2, compensating background), T_el = 500 K: delocalised holes
The energy compared is CP2K's total FORCE_EVAL energy, i.e. the free energy at that T_el, which is the surface the
nuclei move on. Escape energy ΔE(d) = E(d) - E(0) in the same state. Limits (state them with the numbers): static
pull-out, not a kick threshold; excitations held for the whole path, whereas in metallic graphene they decay within
femtoseconds; holes here spread over the 160-atom cell, a localised excitation (constrained DFT, Ehrenfest TDDFT)
is not modelled. So these are bounds on the size of the effect, not a measured lowering.
Usage: dft_excite_scan.py <pristine|si_nb> <gs|hot5k|hot10k|cat2>  -> dft_out/excite_<case>_<state>.json (resumable)
Env: NP, CP2K, WORK, DS (comma list of d in Å, default 0,1.5,2.5,4,6)."""
import os, re, sys, json, time, shutil, subprocess, numpy as np
from ase.io import read
from ase import units

HERE = os.path.dirname(os.path.abspath(__file__))
NP = os.environ.get("NP", os.environ.get("SLURM_NTASKS", "4"))
CP2K = os.environ.get("CP2K", "cp2k.psmp")
WORK = os.environ.get("WORK", f"/dev/shm/{os.environ.get('USER', 'u')}")
DS = [float(x) for x in os.environ.get("DS", "0,1.5,2.5,4,6").split(",")]
STATES = {"gs": (500, 0, 80), "hot5k": (5000, 0, 250), "hot10k": (10000, 0, 450), "cat2": (500, 2, 80)}  # T_el, charge, ADDED_MOS
case, state = sys.argv[1], sys.argv[2]
TEL, CHARGE, ADDED = STATES[state]
base = read(os.path.join(HERE, "models/pristine.extxyz" if case == "pristine" else "models/Si_sub3.extxyz"))
sym = np.array(base.get_chemical_symbols())
if case == "pristine":
    k = int(np.argmin(np.linalg.norm(base.positions[:, :2] - base.cell.diagonal()[:2] / 2, axis=1)))
else:
    si = int(np.where(sym == "Si")[0][0]); dist = base.get_distances(si, range(len(base)), mic=True); dist[si] = 9
    k = int(np.argmin(dist))


def kind(el, basis):
    return f"    &KIND {el}\n      BASIS_SET {basis}\n      POTENTIAL GTH-PBE\n    &END KIND"


def inp(a):
    c = a.cell.diagonal()
    coords = "\n".join(f"      {s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(a.get_chemical_symbols(), a.positions))
    kinds = "\n".join(kind(el, "DZVP-MOLOPT-SR-GTH") for el in sorted(set(a.get_chemical_symbols())))
    return f"""&GLOBAL
  PROJECT sp
  RUN_TYPE ENERGY
  PRINT_LEVEL MEDIUM
&END GLOBAL
&FORCE_EVAL
  METHOD QS
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME GTH_POTENTIALS
    CHARGE {CHARGE}
    &MGRID
      CUTOFF 400
      REL_CUTOFF 50
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-12
    &END QS
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 200
      ADDED_MOS {ADDED}
      &DIAGONALIZATION
        ALGORITHM STANDARD
      &END DIAGONALIZATION
      &SMEAR ON
        METHOD FERMI_DIRAC
        ELECTRONIC_TEMPERATURE [K] {TEL}
      &END SMEAR
      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA 0.2
        NBROYDEN 8
      &END MIXING
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      ABC {c[0]:.8f} {c[1]:.8f} {c[2]:.8f}
      PERIODIC XYZ
    &END CELL
    &COORD
{coords}
    &END COORD
{kinds}
  &END SUBSYS
&END FORCE_EVAL
"""


def one(d):
    a = base.copy(); a.positions[k, 2] += d
    w = os.path.join(WORK, f"{os.environ.get('SLURM_JOB_ID', 'local')}_exc_{case}_{state}_{d:g}"); os.makedirs(w, exist_ok=True)
    open(os.path.join(w, "sp.inp"), "w").write(inp(a))
    if os.environ.get("DRY"): print(open(os.path.join(w, "sp.inp")).read()[:1400]); shutil.rmtree(w); sys.exit()
    t = time.time()
    subprocess.run(f"mpirun -np {NP} {CP2K} -i sp.inp -o sp.out", shell=True, cwd=w, check=False)
    txt = open(os.path.join(w, "sp.out")).read() if os.path.exists(os.path.join(w, "sp.out")) else ""
    m = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy [\[\(]a\.u\.[\]\)]:\s+(-?\d+\.\d+)", txt)
    ok = bool(m) and "SCF run NOT converged" not in txt
    r = dict(d=d, E=float(m[-1]) * units.Hartree if m else None, converged=ok, wall_s=round(time.time() - t))
    if not ok and txt:
        shutil.copy(os.path.join(w, "sp.out"), os.path.join(HERE, "dft_out", f"excite_{case}_{state}_{d:g}_failed.out"))
    shutil.rmtree(w, ignore_errors=True)
    print(r, flush=True)
    return r


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "dft_out"), exist_ok=True)
    out = os.path.join(HERE, "dft_out", f"excite_{case}_{state}.json")
    rows = json.load(open(out))["rows"] if os.path.exists(out) else []
    done = {r["d"] for r in rows if r["converged"]}
    for d in DS:
        if d in done: continue
        rows = [r for r in rows if r["d"] != d] + [one(d)]
        rows.sort(key=lambda r: r["d"])
        e0 = next((r["E"] for r in rows if r["d"] == 0 and r["E"] is not None), None)
        for r in rows: r["dE"] = None if (e0 is None or r["E"] is None) else r["E"] - e0
        json.dump(dict(case=case, state=state, T_el=TEL, charge=CHARGE, kicked_atom=k, rows=rows), open(out, "w"), indent=1)
    print(f"{case} {state}: " + ", ".join(f"d {r['d']:g}: {r['dE']:+.2f} eV" if r.get("dE") is not None else f"d {r['d']:g}: -" for r in rows))
