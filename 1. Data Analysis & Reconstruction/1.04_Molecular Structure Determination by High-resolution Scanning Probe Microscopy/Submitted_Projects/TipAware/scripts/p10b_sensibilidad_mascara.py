"""Sensitivity of the PTCDA rank to the molecule mask.

Usage: python -u scripts/p10b_sensibilidad_mascara.py
Repeats the registration of `p10_validacion_ptcda.py` (same candidates, same simulations, same search; mirror also
free in the refinement) at the instrument's amplitude and with the mask eroded by 0, 7 and 15 px. Deduplicates the
candidates by canonical SMILES (s01 = perylene). Reports the rank of PTCDA and perylene for each mask.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import p10_validacion_ptcda as v  # noqa: E402

M = v.cfg["validacion_ptcda_mascara"]


def fit(args):
    name, base, face, ero = args
    mask = ndi.binary_erosion(v.MASK, iterations=ero) if ero else v.MASK
    d = np.load(base / name / face / f"df_A{M['amplitud_A']:.2f}.npz")
    s = v.log_stack(d["df"], v.SIG)
    r = v.register(v.ELOG, v.ZEXP, s, d["z"], range(0, 360, v.B["paso_angulo_grueso"]), mask=mask, z0_step=v.B["paso_z0_grueso"])
    fine = np.arange(r.angle_deg - v.B["ventana_angulo_fina"], r.angle_deg + v.B["ventana_angulo_fina"] + 0.1, v.B["paso_angulo_fino"])
    r2 = v.register(v.ELOG, v.ZEXP, s, d["z"], fine, mirrors=(False, True), mask=mask, z0_step=1)
    r = r2 if r2.score >= r.score else r
    return {"candidato": name, "cara": face, "erosion_px": ero, "mascara_px": int(mask.sum()), "zncc_local": float(r.score)}


def main():
    smi = {**v.S["candidatos"], **v.V["candidatos_nuevos"]}
    canon = {n: Chem.CanonSmiles(s) for n, s in smi.items()}
    keep, seen = [], set()
    for n in list(v.V["candidatos_nuevos"]) + list(v.S["candidatos"]):
        if canon[n] not in seen:
            seen.add(canon[n]); keep.append(n)
    print(f"{len(keep)} candidatas distintas (de {len(smi)}); descartadas por duplicado: {sorted(set(smi) - set(keep))}", flush=True)
    base = {n: (v.OUT if n in v.V["candidatos_nuevos"] else v.ROOT / v.S["salida"]) for n in keep}
    jobs = [(n, base[n], f, e) for e in M["erosion_px"] for n in keep for f in v.cfg["registro"]["caras"]]
    with Pool(v.V["n_procesos"]) as p:
        rows = list(p.imap_unordered(fit, jobs, chunksize=2))
    t = pd.DataFrame(rows); t.to_csv(v.ROOT / M["tabla"], index=False, float_format="%.4g")
    best = t.groupby(["erosion_px", "candidato"]).zncc_local.max().reset_index()
    for e, g in best.groupby("erosion_px"):
        g = g.sort_values("zncc_local", ascending=False).reset_index(drop=True)
        px = int(t[t.erosion_px == e].mascara_px.iloc[0])
        pos = {n: int(g.index[g.candidato == n][0]) + 1 for n in ("PTCDA", "perileno")}
        print(f"erosión {e} px (máscara {px} px): PTCDA {g.zncc_local[g.candidato == 'PTCDA'].iloc[0]:.3f} puesto {pos['PTCDA']} de {len(g)}; "
              f"perileno {g.zncc_local[g.candidato == 'perileno'].iloc[0]:.3f} puesto {pos['perileno']}; cabeza: "
              + ", ".join(f"{a} {b:.3f}" for a, b in zip(g.candidato[:5], g.zncc_local[:5])), flush=True)
    print("FIN")


if __name__ == "__main__":
    main()
