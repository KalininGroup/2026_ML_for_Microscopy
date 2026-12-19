"""Hybrid (PBE0 truncated Coulomb, default; or HSE06) vs PBE along the DFT-MD kick trajectories: how would a hybrid
functional move the displacement thresholds?
For frames of a PBE DFT-MD kick just below threshold (dft_out/<name>_pos.xyz, 1 frame per fs), single points with
PBE (CP2K, DZVP-MOLOPT-SR-GTH, 400 Ry, Gamma, spin-restricted; SCF by diagonalisation + 500 K smearing for both,
because OT diverged with HSE06 on graphene; env SCFM=ot restores OT) and with HSE06
(ω = 0.11 bohr⁻¹, 25 % short-range exact exchange; ADMM with cFIT3, started from the PBE wavefunction).
Below threshold the kicked atom turns back, so the potential energy rise along the path, ΔE(t) = E(t) - E(0), peaks
near the kick energy. To first order the HSE threshold is the PBE threshold plus [max ΔE_HSE - max ΔE_PBE] over the
same frames (same path; the path itself would change a little with HSE, which this does not capture).
Usage: dft_hse_frames.py <name> <task> <ntasks>   frames i (every STRIDE fs up to TMAX fs) with i % ntasks == task
       e.g. name = dft_si_nb_p_ot_15.43 ; ONE=1: only the first frame of this task (timing test)
FRAMES=0,29: only these frame indices (1 frame per fs), e.g. the start and the turning point of the kick.
Output: dft_out/hse_<name>_<task>.json (resumable). Env: NP, CP2K, WORK, STRIDE (fs, default 2), TMAX (fs, default 60),
     HFMEM (MB per MPI rank for the exchange integrals, default 1500)."""
import os, re, sys, json, time, shutil, subprocess, numpy as np
from ase.io import read
from ase import units

HERE = os.path.dirname(os.path.abspath(__file__))
NP = os.environ.get("NP", os.environ.get("SLURM_NTASKS", "4"))
CP2K = os.environ.get("CP2K", "cp2k.psmp")
WORK = os.environ.get("WORK", f"/dev/shm/{os.environ.get('USER', 'u')}")
STRIDE, TMAX = int(os.environ.get("STRIDE", 2)), float(os.environ.get("TMAX", 60))
HFMEM = int(os.environ.get("HFMEM", 1500))
name, task, ntasks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
base = read(os.path.join(HERE, "models/pristine.extxyz" if "pristine" in name else "models/Si_sub3.extxyz"))
frames = read(os.path.join(HERE, "dft_out", f"{name}_pos.xyz"), index=":")
idx = [int(x) for x in os.environ["FRAMES"].split(",")] if os.environ.get("FRAMES") else [i for i in range(0, len(frames), STRIDE) if i <= TMAX][task::ntasks]

SCF_OT = """    &SCF
      SCF_GUESS {guess}
      EPS_SCF 1.0E-6
      MAX_SCF 30
      &OT
        MINIMIZER DIIS
        PRECONDITIONER FULL_SINGLE_INVERSE
        ENERGY_GAP 0.05
      &END OT
      &OUTER_SCF
        MAX_SCF 15
        EPS_SCF 1.0E-6
      &END OUTER_SCF
      &PRINT
        &RESTART {restart}
        &END RESTART
      &END PRINT
    &END SCF
"""
SCF_DIAG = """    &SCF
      SCF_GUESS {guess}
      EPS_SCF 1.0E-6
      MAX_SCF {MAXSCF}
      ADDED_MOS 80
      &DIAGONALIZATION
        ALGORITHM STANDARD
      &END DIAGONALIZATION
      &SMEAR ON
        METHOD FERMI_DIRAC
        ELECTRONIC_TEMPERATURE [K] 500
      &END SMEAR
      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA {ALPHA}
        NBROYDEN {NBROY}
      &END MIXING
      &PRINT
        &RESTART {restart}
        &END RESTART
      &END PRINT
    &END SCF
"""
SCFM = os.environ.get("SCFM", "diag")  # diag (default): diagonalisation + smearing, robust for metallic graphene; ot: diverged with HSE06
XC_PBE = """    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
"""
FUNC = os.environ.get("FUNC", "pbe0tc")  # pbe0tc (default) | hse06. HSE06's short-range exchange needs a 14.3 Å cutoff
# in CP2K here, more than half our 20 Å cell (CP2K warns of unphysical energies, and we got them: -279265 Ha). PBE0 with a
# truncated Coulomb potential (R_c 9.0 Å < half the cell) plus its long-range correction is CP2K's periodic hybrid.
RC = float(os.environ.get("RC", 9.0))
TCG = os.environ.get("TCG", "/trinity/shared/easybuild/software/CP2K/2023.1-foss-2023a/data/t_c_g.dat")
XC_PBE0TC = f"""    &AUXILIARY_DENSITY_MATRIX_METHOD
      METHOD BASIS_PROJECTION
      ADMM_PURIFICATION_METHOD NONE
      EXCH_CORRECTION_FUNC BECKE88X
      EXCH_SCALING_MODEL NONE
    &END AUXILIARY_DENSITY_MATRIX_METHOD
    &XC
      &XC_FUNCTIONAL
        &PBE
          SCALE_X 0.75
          SCALE_C 1.0
        &END PBE
        &PBE_HOLE_T_C_LR
          CUTOFF_RADIUS {RC}
          SCALE_X 0.25
        &END PBE_HOLE_T_C_LR
      &END XC_FUNCTIONAL
      &HF
        FRACTION 0.25
        &SCREENING
          EPS_SCHWARZ 1.0E-6
          SCREEN_ON_INITIAL_P FALSE
        &END SCREENING
        &INTERACTION_POTENTIAL
          POTENTIAL_TYPE TRUNCATED
          CUTOFF_RADIUS {RC}
          T_C_G_DATA {TCG}
        &END INTERACTION_POTENTIAL
        &MEMORY
          MAX_MEMORY {HFMEM}
          EPS_STORAGE_SCALING 0.1
        &END MEMORY
      &END HF
    &END XC
"""
XC_HSE = f"""    &AUXILIARY_DENSITY_MATRIX_METHOD
      METHOD BASIS_PROJECTION
      ADMM_PURIFICATION_METHOD {'MO_DIAG' if SCFM == 'ot' else 'NONE'}
    &END AUXILIARY_DENSITY_MATRIX_METHOD
    &XC
      &XC_FUNCTIONAL
        &PBE
          SCALE_X 0.0
          SCALE_C 1.0
        &END PBE
        &XWPBE
          SCALE_X -0.25
          SCALE_X0 1.0
          OMEGA 0.11
        &END XWPBE
      &END XC_FUNCTIONAL
      &HF
        FRACTION 0.25
        &SCREENING
          EPS_SCHWARZ 1.0E-6
          SCREEN_ON_INITIAL_P FALSE
        &END SCREENING
        &INTERACTION_POTENTIAL
          POTENTIAL_TYPE SHORTRANGE
          OMEGA 0.11
        &END INTERACTION_POTENTIAL
        &MEMORY
          MAX_MEMORY {HFMEM}
          EPS_STORAGE_SCALING 0.1
        &END MEMORY
      &END HF
    &END XC
"""


def inp(a, hse):
    c = base.cell.diagonal(); sym = a.get_chemical_symbols()
    coords = "\n".join(f"      {s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(sym, a.positions))
    aux = "      BASIS_SET AUX_FIT cFIT3\n" if hse else ""
    kinds = "\n".join(f"    &KIND {e}\n      BASIS_SET DZVP-MOLOPT-SR-GTH\n{aux}      POTENTIAL GTH-PBE\n    &END KIND" for e in sorted(set(sym)))
    files = "    BASIS_SET_FILE_NAME BASIS_MOLOPT\n" + ("    BASIS_SET_FILE_NAME BASIS_ADMM\n    WFN_RESTART_FILE_NAME pbe-RESTART.wfn\n" if hse else "")
    scf = (SCF_OT if SCFM == "ot" else SCF_DIAG).format(MAXSCF=os.environ.get("MAXSCF", 120), ALPHA=os.environ.get("ALPHA", 0.2), NBROY=os.environ.get("NBROY", 8), guess="RESTART" if hse else "ATOMIC", restart="OFF" if hse else "ON")
    return f"""&GLOBAL
  PROJECT {'hse' if hse else 'pbe'}
  RUN_TYPE ENERGY
  PRINT_LEVEL MEDIUM
&END GLOBAL
&FORCE_EVAL
  METHOD QS
  &DFT
{files}    POTENTIAL_FILE_NAME GTH_POTENTIALS
    &MGRID
      CUTOFF 400
      REL_CUTOFF 50
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-12
{"      EPS_PGF_ORB 1.0E-14" + chr(10) + "      EPS_FILTER_MATRIX 0.0" + chr(10) if hse else ""}    &END QS
{scf}{(XC_PBE0TC if FUNC == "pbe0tc" else XC_HSE) if hse else XC_PBE}  &END DFT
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


def energy(w, tag):
    txt = open(os.path.join(w, f"{tag}.out")).read() if os.path.exists(os.path.join(w, f"{tag}.out")) else ""
    m = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy [\[\(](?:a\.u\.|hartree)[\]\)]:\s+(-?\d+\.\d+)", txt)
    ok = bool(m) and "SCF run NOT converged" not in txt
    return (float(m[-1]) * units.Hartree if m else None), ok, txt


def one(i):
    a = frames[i]
    w = os.path.join(WORK, f"{os.environ.get('SLURM_JOB_ID', 'local')}_hse_{name}_{i}"); os.makedirs(w, exist_ok=True)
    r = dict(frame=i, t_fs=float(i))
    for hse in (False, True):
        tag = "hse" if hse else "pbe"
        open(os.path.join(w, f"{tag}.inp"), "w").write(inp(a, hse))
        t = time.time()
        subprocess.run(f"mpirun -np {NP} {CP2K} -i {tag}.inp -o {tag}.out", shell=True, cwd=w, check=False)
        E, ok, txt = energy(w, tag)
        r.update({f"E_{tag}": E, f"conv_{tag}": ok, f"wall_{tag}_s": round(time.time() - t)})
        if not ok and txt:
            shutil.copy(os.path.join(w, f"{tag}.out"), os.path.join(HERE, "dft_out", f"hse_{name}_{i}_{tag}_failed.out"))
            if not hse: break
    shutil.rmtree(w, ignore_errors=True)
    print(r, flush=True)
    return r


if __name__ == "__main__":
    out = os.path.join(HERE, "dft_out", f"{FUNC}_{name}_{task}.json")
    rows = json.load(open(out))["rows"] if os.path.exists(out) else []
    done = {r["frame"] for r in rows if r.get("conv_hse")}
    for i in idx[:1] if os.environ.get("ONE") else idx:
        if i in done: continue
        rows = [r for r in rows if r["frame"] != i] + [one(i)]
        json.dump(dict(name=name, task=task, ntasks=ntasks, functional=("PBE0-TC-LRC, R_c %g Å" % RC if FUNC == "pbe0tc" else "HSE06") + " (ADMM cFIT3) vs PBE", rows=sorted(rows, key=lambda r: r["frame"])),
                  open(out, "w"), indent=1)
