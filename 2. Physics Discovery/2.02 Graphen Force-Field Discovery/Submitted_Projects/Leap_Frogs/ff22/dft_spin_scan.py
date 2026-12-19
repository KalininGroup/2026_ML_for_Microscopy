"""How much does spin polarisation lower the energy of a C atom pulled out of graphene? (CP2K, PBE; static, no MD)
The kicked atom of the pristine threshold runs (same choice as dft_threshold.py) is moved along +z by d, the rest stays
fixed. For each d: spin-restricted (RKS) and spin-unrestricted (UKS, free moment by Fermi-Dirac smearing, kicked atom
starting with a magnetization of 2) single points with the same diagonalisation + smearing SCF. E_UKS - E_RKS(d) is the
energy the restricted runs miss along the sputter path; at large d it tends to the spin energy of a free C atom plus that
of the vacancy. Also a test of the MAGNETIZATION keyword before a spin-unrestricted MD bisection (dft_threshold.py SPIN=1).
Usage: dft_spin_scan.py   -> dft_out/spin_scan.json. Env: NP, CP2K, WORK, DS (comma list of d in A),
     ONLY (uks|rks: one kind only), OUT (output name in dft_out, default spin_scan.json).
UKS needs about twice the memory of RKS: 16 GB for 24 ranks was too little (killed in the first SCF step), use 48 GB."""
import os, re, json, time, shutil, subprocess, numpy as np
from ase.io import read
from ase import units

HERE = os.path.dirname(os.path.abspath(__file__))
NP = os.environ.get("NP", os.environ.get("SLURM_NTASKS", "4"))
CP2K = os.environ.get("CP2K", "cp2k.psmp")
WORK = os.environ.get("WORK", f"/dev/shm/{os.environ.get('USER', 'u')}")
DS = [float(x) for x in os.environ.get("DS", "0,1.5,2.5,4,6").split(",")]
base = read(os.path.join(HERE, "models/pristine.extxyz"))
k = int(np.argmin(np.linalg.norm(base.positions[:, :2] - base.cell.diagonal()[:2] / 2, axis=1)))


def inp(a, uks):
    c = a.cell.diagonal(); sym = a.get_chemical_symbols()
    lab = ["Ck" if (uks and i == k) else s for i, s in enumerate(sym)]
    coords = "\n".join(f"      {s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(lab, a.positions))
    kinds = "    &KIND C\n      BASIS_SET DZVP-MOLOPT-SR-GTH\n      POTENTIAL GTH-PBE\n    &END KIND"
    if uks:
        kinds += "\n    &KIND Ck\n      ELEMENT C\n      BASIS_SET DZVP-MOLOPT-SR-GTH\n      POTENTIAL GTH-PBE\n      MAGNETIZATION 2.0\n    &END KIND"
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
{"    UKS T" + chr(10) if uks else ""}    &MGRID
      CUTOFF 400
      REL_CUTOFF 50
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-12
    &END QS
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 150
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


def one(d, uks):
    a = base.copy(); a.positions[k, 2] += d
    w = os.path.join(WORK, f"{os.environ.get('SLURM_JOB_ID', 'local')}_spin_{d:g}_{int(uks)}"); os.makedirs(w, exist_ok=True)
    open(os.path.join(w, "sp.inp"), "w").write(inp(a, uks))
    t = time.time()
    subprocess.run(f"mpirun -np {NP} {CP2K} -i sp.inp -o sp.out", shell=True, cwd=w, check=False)
    txt = open(os.path.join(w, "sp.out")).read() if os.path.exists(os.path.join(w, "sp.out")) else ""
    m = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy [\[\(]a\.u\.[\]\)]:\s+(-?\d+\.\d+)", txt)
    sp = re.findall(r"Integrated absolute spin density\s*:?\s+(-?\d+\.\d+)", txt)
    ok = bool(m) and "SCF run NOT converged" not in txt
    r = dict(d=d, uks=uks, E=float(m[-1]) * units.Hartree if m else None, converged=ok,
             abs_spin=float(sp[-1]) if sp else None, wall_s=round(time.time() - t))
    if not ok:
        os.makedirs(os.path.join(HERE, "dft_out"), exist_ok=True)
        shutil.copy(os.path.join(w, "sp.out"), os.path.join(HERE, "dft_out", f"spin_scan_{d:g}_{int(uks)}_failed.out")) if txt else None
        r["error_tail"] = txt[-1500:]
    shutil.rmtree(w, ignore_errors=True)
    print(r if ok else {x: r[x] for x in r if x != "error_tail"}, flush=True)
    return r


if __name__ == "__main__":
    out = os.path.join(HERE, "dft_out", os.environ.get("OUT", "spin_scan.json")); os.makedirs(os.path.dirname(out), exist_ok=True)
    kinds = {"uks": (True,), "rks": (False,)}.get(os.environ.get("ONLY", ""), (True, False))
    rows = []
    for d in DS:
        for uks in kinds:  # UKS first: tests the MAGNETIZATION keyword right away
            rows.append(one(d, uks))
            json.dump(dict(kicked_atom=k, rows=rows), open(out, "w"), indent=1)
    for d in DS:
        u = next((r for r in rows if r["d"] == d and r["uks"]), None); r_ = next((r for r in rows if r["d"] == d and not r["uks"]), None)
        if u and r_ and u["E"] is not None and r_["E"] is not None:
            print(f"d = {d:4.1f} A: E_UKS - E_RKS = {u['E'] - r_['E']:+.3f} eV, |spin| = {u['abs_spin']}")
