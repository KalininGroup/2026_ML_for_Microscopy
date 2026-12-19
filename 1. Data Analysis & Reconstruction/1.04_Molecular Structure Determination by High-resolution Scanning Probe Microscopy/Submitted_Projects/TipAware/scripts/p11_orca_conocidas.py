"""DFT and QTAIM of the known molecules (project DFT levels; Hirshfeld charges in the single point).

Usage: python -u scripts/p11_orca_conocidas.py <molecule>      (H2Pc or TOAT; block `conocidas_atomos`)
Chain: RDKit (project seed) → xTB → ORCA r2SCAN-3c (opt) → ωB97X-D4/def2-TZVP + Hirshfeld (single point)
→ orca_2aim → Multiwfn (critical points). Resumable. Gas phase, as everywhere in the project.
"""
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
A, O = cfg["conocidas_atomos"], cfg["orca"]
mol = sys.argv[1]
wd = ROOT / A["salida_orca"] / mol; wd.mkdir(parents=True, exist_ok=True)
ORCA_DIR = Path.home() / "soft/orca"


def ok(out):
    return out.exists() and "ORCA TERMINATED NORMALLY" in out.read_text(errors="ignore")


def run(name, keywords, xyz_file):
    inp, out = wd / f"{name}.inp", wd / f"{name}.out"
    if ok(out):
        print(mol, name, "ya hecho", flush=True); return
    inp.write_text(f"! {keywords}\n%maxcore {O['maxcore_MB']}\n%pal nprocs {O['nprocs_por_trabajo']} end\n* xyzfile 0 1 {xyz_file}\n")
    subprocess.run([str(ROOT / "scripts/orca_run.sh"), str(inp)], check=False)
    if not ok(out):
        sys.exit(f"{mol} {name}: ORCA no terminó con normalidad (ver {out})")
    print(mol, name, "hecho", flush=True)


if not (wd / "xtb" / "xtbopt.xyz").exists():
    s, x0 = sim.embed(A["moleculas"][mol]["smiles"], cfg["semilla"])
    x, e = sim.xtb_optimize(s, x0, wd / "xtb", 4, cfg["xtb"]["metodo"])
    print(mol, "xTB", e, flush=True)
(wd / "inicio.xyz").write_text((wd / "xtb" / "xtbopt.xyz").read_text())
run("opt", O["geometria"], "inicio.xyz")
run("sp", f"{O['densidad']} {A['orca_sp_extra']}", "opt.xyz")
if not (wd / "sp.wfx").exists():
    env = {"LD_LIBRARY_PATH": f"{Path.home()}/soft/openmpi/lib64:{ORCA_DIR}:{ORCA_DIR}/lib", "PATH": "/usr/bin:/bin"}
    subprocess.run([str(ORCA_DIR / "orca_2aim"), "sp"], cwd=wd, env=env, stdout=open(wd / "orca_2aim.log", "w"), stderr=subprocess.STDOUT)
if (wd / "sp.wfx").exists() and not (wd / "CPprop.txt").exists():
    p = subprocess.run([str(ROOT / "scripts/multiwfn_run.sh"), str(wd / "sp.wfx")], input="2\n2\n3\n7\n0\n-10\nq\n",
                       text=True, capture_output=True)
    (wd / "multiwfn.log").write_text(p.stdout[-200000:])
print(mol, "FIN", "CPprop" if (wd / "CPprop.txt").exists() else "sin CPprop", flush=True)
