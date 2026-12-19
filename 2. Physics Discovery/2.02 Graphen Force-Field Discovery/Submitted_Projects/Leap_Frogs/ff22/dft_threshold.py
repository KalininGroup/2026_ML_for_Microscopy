"""Displacement threshold by DFT-MD (CP2K, PBE) - the same kick test as md_threshold.py, without MACE.
Purpose: check whether the +2.57 eV MACE offset (fitted on pristine graphene) is the same for the C next to the Si.
Usage: dft_threshold.py <pristine|si_nb> <dir +1/-1> <Elo> <Ehi>      (bisection, 0.5 eV resolution, resumable)
       dft_threshold.py <case> <dir> <E> <E>                          (one run; with STEPS=20 a timing test)
Env: NP (MPI ranks, default $SLURM_NTASKS), TFS (fs, default 120), DT (fs, 0.25), STEPS (overrides TFS/DT),
     WORK (scratch root, default /dev/shm/$USER), CP2K (command, default cp2k.psmp),
     SCF (diag = diagonalisation + smearing, default; ot = orbital transformation, faster, needs a gap),
     SPIN=1 (spin-unrestricted, UKS: a sputtered C atom is a triplet, broken bonds and the vacancy are magnetic).
     With SCF=diag the moment is free (smearing) and the kicked atom starts with a magnetization of 2 (its own kind
     Ck) so the solution can break spin symmetry; with SCF=ot the multiplicity is fixed to 3 (OT has no smearing).
Kick along +-z, or tilted by THETA/PHI (env, degrees; same convention as md_threshold.py). The end state is classified from the last MD frame with md_threshold's rules, so
compare with the MACE 120 fs runs without QUENCH. PBE, spin-restricted, DZVP-MOLOPT-SR-GTH, 400 Ry, Gamma point,
Fermi-Dirac smearing (graphene is a semimetal). Spin restriction raises the energy of a sputtered C atom: the
absolute threshold is biased upward, the pristine/si_nb difference much less (same error in both)."""
import os, re, sys, json, time, shutil, subprocess, numpy as np
from ase.io import read
from ase import units

case, sgn, Elo, Ehi = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
TFS, DT = float(os.environ.get("TFS", 120.0)), float(os.environ.get("DT", 0.25))
STEPS = int(os.environ.get("STEPS", round(TFS / DT)))
NP = os.environ.get("NP", os.environ.get("SLURM_NTASKS", "4"))
CP2K = os.environ.get("CP2K", "cp2k.psmp")
WORK = os.environ.get("WORK", f"/dev/shm/{os.environ.get('USER', 'u')}")
HERE = os.path.dirname(os.path.abspath(__file__))
base = read(os.path.join(HERE, "models/pristine.extxyz" if case == "pristine" else "models/Si_sub3.extxyz"))
sym = np.array(base.get_chemical_symbols())
if case == "pristine":  # same atom choice as md_threshold.py
    k = int(np.argmin(np.linalg.norm(base.positions[:, :2] - base.cell.diagonal()[:2] / 2, axis=1))); si = None
else:
    si = int(np.where(sym == "Si")[0][0]); d = base.get_distances(si, range(len(base)), mic=True); d[si] = 9
    k = int(np.argmin(d))
SPIN = os.environ.get("SPIN", "0") == "1"
THETA, PHI = (float(os.environ.get(x, 0.0)) for x in ("THETA", "PHI"))  # tilted kick, same convention as md_threshold.py
ref = base.get_distance(k, si if si is not None else int(np.argsort(base.get_distances(k, range(len(base)), mic=True))[1]), mic=True, vector=True)
e1 = np.r_[ref[:2], 0] / np.hypot(*ref[:2]); e2 = np.cross([0, 0, 1], e1)
NHAT = np.sin(np.radians(THETA)) * (np.cos(np.radians(PHI)) * e1 + np.sin(np.radians(PHI)) * e2) + np.r_[0, 0, sgn * np.cos(np.radians(THETA))]
TAG = f"dft_{case}_{'p' if sgn > 0 else 'm'}" + (f"_t{THETA:g}_f{PHI:g}" if THETA > 0 else "") + ("_ot" if os.environ.get("SCF") == "ot" else "") + ("_uks" if SPIN else "")
Z0SI = None if si is None else np.sign(base.positions[si, 2] - np.median(base.positions[:, 2]))


def classify(a, p0):  # copy of md_threshold.classify
    zc = np.median(a.positions[:, 2]); dk = a.positions[k] - p0[k]
    out = dict(dz_k=float(a.positions[k, 2] - zc), dxy_k=float(np.hypot(*dk[:2])))
    nb = a.get_distances(k, [i for i in range(len(a)) if i != k], mic=True); out["k_nbonds"] = int((nb < 2.0).sum())
    if si is not None:
        ds = a.positions[si] - p0[si]; out["dxy_si"] = float(np.hypot(*ds[:2])); out["dz_si"] = float(a.positions[si, 2] - zc)
        nbs = a.get_distances(si, [i for i in range(len(a)) if i != si], mic=True); out["si_nbonds"] = int((nbs < 2.2).sum())
    sput = abs(out["dz_k"]) > 4.0 and out["k_nbonds"] == 0
    moved = out["dxy_k"] > 0.8 or (si is not None and (out["dxy_si"] > 0.8 or np.sign(out["dz_si"]) != Z0SI))
    out["event"] = "sputter" if sput else ("rearranged" if moved else "none")
    return out


SCF_DIAG = """    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 60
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
        ALPHA 0.2
        NBROYDEN 8
      &END MIXING
      &PRINT
        &RESTART OFF
        &END RESTART
      &END PRINT
    &END SCF
"""
SCF_OT = """    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 30
      &OT
        MINIMIZER DIIS
        PRECONDITIONER FULL_SINGLE_INVERSE
        ENERGY_GAP 0.05
      &END OT
      &OUTER_SCF
        MAX_SCF 10
        EPS_SCF 1.0E-6
      &END OUTER_SCF
      &PRINT
        &RESTART OFF
        &END RESTART
      &END PRINT
    &END SCF
"""
SCF = os.environ.get("SCF", "diag")  # diag: diagonalisation + Fermi-Dirac smearing; ot: orbital transformation (needs a gap)


def cp2k_input(E):
    v = np.zeros((len(base), 3))  # kick: ASE velocity (A per ASE time unit) -> A/fs -> bohr per atomic time unit
    v[k] = NHAT * np.sqrt(2 * E / base.get_masses()[k]) * units.fs / units.Bohr * 0.02418884326
    c = base.cell.diagonal()
    lab = [("Ck" if (SPIN and i == k) else s) for i, s in enumerate(sym)]
    coords = "\n".join(f"      {s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(lab, base.positions))
    vel = "\n".join(f"      {x:.10e} {y:.10e} {z:.10e}" for x, y, z in v)
    kinds = "\n".join(f"    &KIND {e}\n      BASIS_SET DZVP-MOLOPT-SR-GTH\n      POTENTIAL GTH-PBE\n    &END KIND"
                      for e in sorted(set(sym)))
    if SPIN and SCF != "ot":
        kinds += "\n    &KIND Ck\n      ELEMENT C\n      BASIS_SET DZVP-MOLOPT-SR-GTH\n      POTENTIAL GTH-PBE\n      MAGNETIZATION 2.0\n    &END KIND"
    elif SPIN:
        coords = coords.replace("      Ck ", "      C ")
    scf = SCF_OT if SCF == "ot" else SCF_DIAG
    spin = ("    UKS T\n" + ("    MULTIPLICITY 3\n" if SCF == "ot" else "")) if SPIN else ""
    return f"""&GLOBAL
  PROJECT md
  RUN_TYPE MD
  PRINT_LEVEL LOW
&END GLOBAL
&MOTION
  &MD
    ENSEMBLE NVE
    STEPS {STEPS}
    TIMESTEP {DT}
    TEMPERATURE 0
  &END MD
  &PRINT
    &TRAJECTORY
      FORMAT XYZ
      &EACH
        MD 4
      &END EACH
    &END TRAJECTORY
    &VELOCITIES OFF
    &END VELOCITIES
    &RESTART OFF
    &END RESTART
    &RESTART_HISTORY OFF
    &END RESTART_HISTORY
  &END PRINT
&END MOTION
&FORCE_EVAL
  METHOD QS
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME GTH_POTENTIALS
{spin}    &MGRID
      CUTOFF 400
      REL_CUTOFF 50
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-12
      EXTRAPOLATION ASPC
      EXTRAPOLATION_ORDER 3
    &END QS
{scf}    &XC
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
    &VELOCITY
{vel}
    &END VELOCITY
{kinds}
  &END SUBSYS
&END FORCE_EVAL
"""


def run(E):
    name = f"{TAG}_{E:g}"
    w = os.path.join(WORK, f"{os.environ.get('SLURM_JOB_ID', 'local')}_{name}"); os.makedirs(w, exist_ok=True)
    open(os.path.join(w, "md.inp"), "w").write(cp2k_input(E))
    t = time.time()
    subprocess.run(f"mpirun -np {NP} {CP2K} -i md.inp -o md.out", shell=True, cwd=w, check=False)
    dt = time.time() - t
    os.makedirs(os.path.join(HERE, "dft_out"), exist_ok=True)
    for f, g in (("md.out", f"{name}.out"), ("md-pos-1.xyz", f"{name}_pos.xyz"), ("md-1.ener", f"{name}.ener")):
        if os.path.exists(os.path.join(w, f)): shutil.copy(os.path.join(w, f), os.path.join(HERE, "dft_out", g))
    px = os.path.join(w, "md-pos-1.xyz")
    if SPIN and os.path.exists(px):  # the kicked atom's own kind label Ck -> C, for ASE
        txt = open(px).read()  # read first: open(px, "w") would truncate it
        open(px, "w").write(re.sub(r"^(\s*)Ck(\s)", r"\1C\2", txt, flags=re.M))
        shutil.copy(px, os.path.join(HERE, "dft_out", f"{name}_pos.xyz"))
    frames = read(px, index=":")
    shutil.rmtree(w, ignore_errors=True)
    a = frames[-1]; a.cell = base.cell; a.pbc = base.pbc
    out = dict(E=E, **classify(a, base.positions), t_fs=(len(frames) - 1) * 4 * DT, wall_s=round(dt), steps=STEPS)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    if Elo == Ehi:
        r = run(Elo)
        json.dump(dict(case=case, dir=sgn, run=r), open(os.path.join(HERE, "dft_out", f"{TAG}_one_{Elo:g}_{STEPS}.json"), "w"), indent=1)
        sys.exit()
    fn = os.path.join(HERE, f"md_thr_{TAG}.json")
    log = json.load(open(fn))["runs"] if os.path.exists(fn) else []  # resume after a time-out
    lo, hi = Elo, Ehi
    for r in log: lo, hi = (r["E"], hi) if r["event"] == "none" else (lo, r["E"])
    while hi - lo > 0.5:
        mid = round((lo + hi) / 2, 2); log.append(run(mid))
        if log[-1]["event"] == "none": lo = mid
        else: hi = mid
        json.dump(dict(case=case, dir=sgn, method="DFT-MD PBE (CP2K)", tfs=STEPS * DT, threshold=[lo, hi], runs=log),
                  open(fn, "w"), indent=1)
    print("threshold between", lo, "and", hi, "eV")
