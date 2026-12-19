"""DFT energies and forces (CP2K, PBE) for the fine-tuning frames in ft/frames.extxyz (ft_data.py select; env FRAMES picks
another file in ft/, e.g. frames_v2.extxyz from ft_data.py select_v2).
Usage: dft_singlepoint.py <task> <ntasks>    frames fid % ntasks == task, one CP2K ENERGY_FORCE run each (resumable)
       dft_singlepoint.py <task> <ntasks> 1  only the first frame of this task (timing and parser test)
Same level of theory as dft_threshold.py with SCF=ot (PBE, DZVP-MOLOPT-SR-GTH, 400 Ry, Gamma point, spin-restricted,
OT with an outer SCF loop), so the fine-tuned model reproduces the potential the DFT kick tests ran on. The settings are
copied from dft_threshold.py: keep the two in step. Output: ft/sp/<src>_<t_fs>.extxyz with info dft_energy (eV),
converged, wall_s and arrays dft_forces (eV/A). Env: NP (MPI ranks, default $SLURM_NTASKS), CP2K, WORK."""
import os, re, sys, time, shutil, subprocess, numpy as np
from ase.io import read, write
from ase import units

HERE = os.path.dirname(os.path.abspath(__file__))
NP = os.environ.get("NP", os.environ.get("SLURM_NTASKS", "4"))
CP2K = os.environ.get("CP2K", "cp2k.psmp")
WORK = os.environ.get("WORK", f"/dev/shm/{os.environ.get('USER', 'u')}")
SP = os.path.join(HERE, "ft", "sp")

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
        MAX_SCF 20
        EPS_SCF 1.0E-6
      &END OUTER_SCF
      &PRINT
        &RESTART OFF
        &END RESTART
      &END PRINT
    &END SCF
"""


def cp2k_input(a):
    c = a.cell.diagonal()
    coords = "\n".join(f"      {s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(a.get_chemical_symbols(), a.positions))
    kinds = "\n".join(f"    &KIND {e}\n      BASIS_SET DZVP-MOLOPT-SR-GTH\n      POTENTIAL GTH-PBE\n    &END KIND"
                      for e in sorted(set(a.get_chemical_symbols())))
    return f"""&GLOBAL
  PROJECT sp
  RUN_TYPE ENERGY_FORCE
  PRINT_LEVEL MEDIUM
&END GLOBAL
&FORCE_EVAL
  METHOD QS
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME GTH_POTENTIALS
    &MGRID
      CUTOFF 400
      REL_CUTOFF 50
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-12
    &END QS
{SCF_OT}    &XC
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
  &PRINT
    &FORCES ON
    &END FORCES
  &END PRINT
&END FORCE_EVAL
"""


def parse(text, n):
    """Total energy (eV) and forces (eV/A) from a CP2K ENERGY_FORCE output; converged flag."""
    m = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy [\[\(]a\.u\.[\]\)]:\s+(-?\d+\.\d+)", text)
    E = float(m[-1]) * units.Hartree if m else None
    F, block = [], text.rsplit("ATOMIC FORCES in", 1)
    if len(block) == 2:
        for line in block[1].splitlines()[1:]:
            if "SUM OF ATOMIC FORCES" in line: break
            t = line.split()
            if len(t) == 6 and t[0].isdigit(): F.append([float(x) for x in t[3:]])
    F = np.array(F) * units.Hartree / units.Bohr if len(F) == n else None
    ok = E is not None and F is not None and "SCF run NOT converged" not in text
    return E, F, ok


def key(a):  # file name from the frame's origin, so a re-run of ft_data.py select (new fids) reuses finished frames
    return f"{a.info['src']}_{a.info['t_fs']:g}"


def done(a):
    f = os.path.join(SP, key(a) + ".extxyz")
    return os.path.exists(f) and bool(read(f).info.get("converged", False))


def run(a):
    fid = a.info["fid"]
    w = os.path.join(WORK, f"{os.environ.get('SLURM_JOB_ID', 'local')}_sp_{fid:04d}"); os.makedirs(w, exist_ok=True)
    open(os.path.join(w, "sp.inp"), "w").write(cp2k_input(a))
    t = time.time()
    subprocess.run(f"mpirun -np {NP} {CP2K} -i sp.inp -o sp.out", shell=True, cwd=w, check=False)
    text = open(os.path.join(w, "sp.out")).read() if os.path.exists(os.path.join(w, "sp.out")) else ""
    E, F, ok = parse(text, len(a))
    b = a.copy(); b.calc = None
    b.info.update(dft_energy=E if E is not None else 0.0, converged=bool(ok), wall_s=round(time.time() - t))
    b.arrays["dft_forces"] = F if F is not None else np.zeros((len(a), 3))
    write(os.path.join(SP, key(a) + ".extxyz"), b)
    if not ok and text: shutil.copy(os.path.join(w, "sp.out"), os.path.join(SP, key(a) + "_failed.out"))
    shutil.rmtree(w, ignore_errors=True)
    print(f"frame {fid} ({a.info.get('src')}, t={a.info.get('t_fs')} fs): E={E} eV, "
          f"|F|max={np.abs(F).max() if F is not None else None}, converged={ok}, {b.info['wall_s']} s", flush=True)


if __name__ == "__main__":
    task, ntasks = int(sys.argv[1]), int(sys.argv[2]); one = len(sys.argv) > 3
    os.makedirs(SP, exist_ok=True)
    frames = [a for a in read(os.path.join(HERE, "ft", os.environ.get("FRAMES", "frames.extxyz")), ":") if a.info["fid"] % ntasks == task]
    todo = [a for a in frames if not done(a)]  # missing or not converged
    print(f"task {task}/{ntasks}: {len(frames)} frames, {len(todo)} to do", flush=True)
    for a in todo[:1] if one else todo:
        run(a)
