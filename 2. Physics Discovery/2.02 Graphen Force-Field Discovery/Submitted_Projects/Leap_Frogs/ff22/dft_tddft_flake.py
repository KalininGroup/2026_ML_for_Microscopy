"""Excited-state escape curves of a localised excitation: linear-response TDDFT (CP2K TDDFPT) on hydrogen-terminated
flakes (make_flakes.py; 52 atoms, a gap, unlike the metallic periodic sheet). The kicked atom (C next to Si, or the centre
C of the pristine flake) is pulled out along +z by d, the rest frozen; at each d the ground state and the lowest NSTATES
singlet excitations. Excited-state energy E_n(d) = E_0(d) + ω_n(d); escape on state n = E_n(d) - E_n(0).
Static: no dynamics, no lifetime; a localised excitation that lasts long enough is assumed. Semilocal TDDFT underestimates
bond excitations, hence also PBE0 (ADMM cFIT3). Non-periodic cell, wavelet Poisson solver.
Usage: dft_tddft_flake.py <si|pristine> <pbe|pbe0>  -> dft_out/tddft_<case>_<func>.json (resumable)
Env: NP, CP2K, WORK, DS (default 0,1,1.5,2,2.5,3.5), NSTATES (default 20)."""
import os, re, sys, json, time, shutil, subprocess, numpy as np
from ase.io import read
from ase import units

HERE = os.path.dirname(os.path.abspath(__file__))
NP = os.environ.get("NP", os.environ.get("SLURM_NTASKS", "4"))
CP2K = os.environ.get("CP2K", "cp2k.psmp")
WORK = os.environ.get("WORK", f"/dev/shm/{os.environ.get('USER', 'u')}")
DS = [float(x) for x in os.environ.get("DS", "0,1,1.5,2,2.5,3.5").split(",")]
NST = int(os.environ.get("NSTATES", 20))
case, func = sys.argv[1], sys.argv[2]
base = read(os.path.join(HERE, "models", f"flake_{case}.extxyz")); k = int(base.info["kicked"])
BOX = (26.0, 26.0, 26.0)  # cubic (wavelet Poisson); 30 Å ran out of 32 GB in TDDFPT

XC = {"pbe": """    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
""", "pbe0": """    &AUXILIARY_DENSITY_MATRIX_METHOD
      METHOD BASIS_PROJECTION
      ADMM_PURIFICATION_METHOD NONE
    &END AUXILIARY_DENSITY_MATRIX_METHOD
    &XC
      &XC_FUNCTIONAL PBE0
      &END XC_FUNCTIONAL
      &HF
        &SCREENING
          EPS_SCHWARZ 1.0E-8
        &END SCREENING
        &MEMORY
          MAX_MEMORY 1500
        &END MEMORY
      &END HF
    &END XC
"""}


def inp(a):
    a = a.copy(); a.positions += np.array(BOX) / 2 - a.positions.mean(0)
    coords = "\n".join(f"      {s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(a.get_chemical_symbols(), a.positions))
    aux = "      BASIS_SET AUX_FIT cFIT3\n" if func == "pbe0" else ""
    kinds = "\n".join(f"    &KIND {e}\n      BASIS_SET DZVP-MOLOPT-SR-GTH\n{aux}      POTENTIAL GTH-PBE\n    &END KIND"
                      for e in sorted(set(a.get_chemical_symbols())))
    files = "    BASIS_SET_FILE_NAME BASIS_MOLOPT\n" + ("    BASIS_SET_FILE_NAME BASIS_ADMM\n" if func == "pbe0" else "")
    return f"""&GLOBAL
  PROJECT td
  RUN_TYPE ENERGY
  PRINT_LEVEL MEDIUM
&END GLOBAL
&FORCE_EVAL
  METHOD QS
  &PROPERTIES
    &TDDFPT
      NSTATES {NST}
      MAX_ITER 60
      MAX_KV 40
      CONVERGENCE 1.0E-5
    &END TDDFPT
  &END PROPERTIES
  &DFT
{files}    POTENTIAL_FILE_NAME GTH_POTENTIALS
    &MGRID
      CUTOFF 400
      REL_CUTOFF 50
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-12
      EPS_PGF_ORB 1.0E-14
    &END QS
    &POISSON
      PERIODIC NONE
      POISSON_SOLVER WAVELET
    &END POISSON
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-7
      MAX_SCF 40
      &OT
        MINIMIZER DIIS
        PRECONDITIONER FULL_ALL
      &END OT
      &OUTER_SCF
        MAX_SCF 15
        EPS_SCF 1.0E-7
      &END OUTER_SCF
    &END SCF
{XC[func]}  &END DFT
  &SUBSYS
    &CELL
      ABC {BOX[0]} {BOX[1]} {BOX[2]}
      PERIODIC NONE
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
    w = os.path.join(WORK, f"{os.environ.get('SLURM_JOB_ID', 'local')}_td_{case}_{func}_{d:g}"); os.makedirs(w, exist_ok=True)
    open(os.path.join(w, "td.inp"), "w").write(inp(a))
    if os.environ.get("DRY"): print(open(os.path.join(w, "td.inp")).read()[:900]); shutil.rmtree(w); sys.exit()
    t = time.time()
    subprocess.run(f"mpirun -np {NP} {CP2K} -i td.inp -o td.out", shell=True, cwd=w, check=False)
    txt = open(os.path.join(w, "td.out")).read() if os.path.exists(os.path.join(w, "td.out")) else ""
    m = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy [\[\(](?:a\.u\.|hartree)[\]\)]:\s+(-?\d+\.\d+)", txt)
    # excitation table: " TDDFPT|      1       3.04622     ..." (state, energy in eV, ...)
    ex = [(int(s), float(e)) for s, e in re.findall(r"^\s*TDDFPT\|\s+(\d+)\s+(-?\d+\.\d+)", txt, flags=re.M)]
    ex = [e for s, e in sorted(dict(ex).items())]
    ok = bool(m) and "SCF run NOT converged" not in txt and len(ex) > 0
    r = dict(d=d, E0=float(m[-1]) * units.Hartree if m else None, omega=ex, converged=ok, wall_s=round(time.time() - t))
    os.makedirs(os.path.join(HERE, "dft_out"), exist_ok=True)
    if txt: shutil.copy(os.path.join(w, "td.out"), os.path.join(HERE, "dft_out", f"tddft_{case}_{func}_{d:g}.out"))
    shutil.rmtree(w, ignore_errors=True)
    print({x: r[x] for x in ("d", "E0", "converged", "wall_s")}, "omega", ex[:5], flush=True)
    return r


if __name__ == "__main__":
    out = os.path.join(HERE, "dft_out", f"tddft_{case}_{func}.json")
    rows = json.load(open(out))["rows"] if os.path.exists(out) else []
    done = {r["d"] for r in rows if r["converged"]}
    for d in DS:
        if d in done: continue
        rows = [r for r in rows if r["d"] != d] + [one(d)]
        rows.sort(key=lambda r: r["d"])
        json.dump(dict(case=case, func=func, kicked=k, nstates=NST, rows=rows), open(out, "w"), indent=1)
