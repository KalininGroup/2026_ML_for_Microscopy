"""Simulations of the variants with tip parameters different from the method's (for test V1).

Usage: python -u scripts/p3_sims_desajuste.py
Reuses the already aligned geometries of `variantes.salida` and the same box; writes df_k<k>_q<q>_A<a>.npz.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
V, P = cfg["variantes"], cfg["ppafm"]
GROUPS = yaml.safe_load(open(ROOT / "configs/validacion.yaml"))["biblioteca_R"]
OUT = ROOT / V["salida"]
MAIN = OUT          # la caja se toma SIEMPRE de la R = H principal, para que el marco sea el de las demás simulaciones
# B2 (16-12): `--carpeta X` simula las puntas de desajuste para otro juego de confórmeros (p. ej. variantes_v3_c46)
if "--carpeta" in sys.argv:
    OUT = ROOT / sys.argv[sys.argv.index("--carpeta") + 1]
COMBOS = [tuple(c) for c in cfg["desajuste"]["combos"]]


def one(args):
    g, face = args
    s, y = sim.read_xyz(OUT / g / f"geometria_{face}.xyz")
    _, ref = sim.read_xyz(MAIN / "H" / f"geometria_{face}.xyz")
    m = P["margen_A"] + V["margen_extra_A"]
    box = (ref[:, :2].min(0) - m, ref[:, :2].max(0) + m)
    stacks, lo = sim.run_ppafm_grid(s, y, sim.xtb_charges(OUT / g / "xtb"), OUT / g / f"{face}_desajuste", P, COMBOS, 2, box=box)
    for (k, q, a), st in stacks.items():
        np.savez_compressed(OUT / g / face / f"df_k{k}_q{q}_A{a:.2f}.npz", df=st.df_Hz, z=st.z_A, lo=lo)
    return g, face


if __name__ == "__main__":
    with Pool(max(1, cfg["n_procesos"] // 2)) as p:
        for r in p.imap_unordered(one, [(g, f) for g in GROUPS for f in cfg["registro"]["caras"]]):
            print("hecho", *r, flush=True)
    print("FIN")
