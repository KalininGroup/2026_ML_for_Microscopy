"""Simulator sanity check: with which tip parameters and at which heights does ppafm give images in which the ring
detector recovers the rings of planar molecules of known structure?

Usage: python -u scripts/p2_cordura_simulador.py [configs/simulacion.yaml]
For each molecule, lateral stiffness, tip charge and amplitude, a z window slides over the simulated stack and the
rings recovered (within `tolerancia_centro_A` of a true centre) and false ones are counted.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402
from afmstruct.graph import ring_centres  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs/simulacion.yaml"))
C = cfg["cordura"]
RP = yaml.safe_load(open(ROOT / "configs/pilas.yaml"))["anillos"]
OUT = ROOT / C["salida"]
COMBOS = [(k, q) for k in C["klat_N_m"] for q in C["carga_punta_e"]]


def one(item):
    name, smi = item
    s, x0 = sim.embed(smi, cfg["semilla"])
    x, e = sim.xtb_optimize(s, x0, OUT / name / "xtb", 2, cfg["xtb"]["metodo"])
    q = sim.xtb_charges(OUT / name / "xtb")
    y = sim.orient(s, x, "arriba")
    stacks, lo = sim.run_ppafm_grid(s, y, q, OUT / name / "ppafm", cfg["ppafm"], COMBOS, 2)
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))                      # mismo orden de átomos que `embed`
    true = np.array([y[list(r), :2].mean(0) - lo for r in mol.GetRingInfo().AtomRings()])   # (x, y) en la caja simulada
    rows = []
    for (k, qq, a), st in stacks.items():
        np.savez_compressed(OUT / name / f"df_k{k}_q{qq}_A{a:.2f}.npz", df=st.df_Hz, z=st.z_A, centros=true)
        nwin = int(round(C["ventana_z_A"] / (st.z_A[1] - st.z_A[0])))
        for i0 in range(0, len(st.z_A) - nwin):
            sub = slice(i0, i0 + nwin + 1)
            r = ring_centres(st.df_Hz[sub], st.z_A[sub], st.dx_A, RP)
            found = r[["x_A", "y_A"]].to_numpy() if len(r) else np.zeros((0, 2))
            d = np.linalg.norm(found[:, None] - true[None], axis=2) if len(found) else np.zeros((0, len(true)))
            ok = (d.min(0) < C["tolerancia_centro_A"]).sum() if len(found) else 0
            false = int((d.min(1) >= C["tolerancia_centro_A"]).sum()) if len(found) else 0
            rows.append({"molecula": name, "klat_N_m": k, "carga_e": qq, "amplitud_A": a, "z_sonda_min_A": st.z_A[i0],
                         "anillos_reales": len(true), "recuperados": int(ok), "falsos": false,
                         "df_max_Hz": float(st.df_Hz[i0].max()), "df_min_Hz": float(st.df_Hz[i0].min())})
    return rows


def main():
    with Pool(len(C["moleculas"])) as p:
        rows = [r for rs in p.map(one, list(C["moleculas"].items())) for r in rs]
    t = pd.DataFrame(rows)
    t["perfecto"] = (t.recuperados == t.anillos_reales) & (t.falsos == 0)
    t.to_csv(ROOT / C["tabla"], index=False, float_format="%.4g")
    g = t.groupby(["klat_N_m", "carga_e", "amplitud_A", "z_sonda_min_A"]).perfecto.all().reset_index()
    res = g[g.perfecto].groupby(["klat_N_m", "carga_e", "amplitud_A"]).z_sonda_min_A.agg(["min", "max", "count"])
    print("Combinaciones con TODOS los anillos de las dos moléculas y sin falsos (intervalo de altura de sonda):")
    print(res.to_string() if len(res) else "  ninguna")
    print(t.groupby(["molecula", "klat_N_m", "carga_e", "amplitud_A"]).agg(mejor_recuperados=("recuperados", "max"),
          reales=("anillos_reales", "first"), ventanas_perfectas=("perfecto", "sum")).to_string())


if __name__ == "__main__":
    main()
