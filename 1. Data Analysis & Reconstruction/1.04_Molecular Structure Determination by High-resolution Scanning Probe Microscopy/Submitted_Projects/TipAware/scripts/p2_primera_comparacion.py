"""First simulation–measurement comparison (exploratory): molecule 4 of the article against the measured stack.

Usage: python -u scripts/p2_primera_comparacion.py [configs/simulacion.yaml]
NOT a validation and does not rank candidates: there was no model error or calibration yet.
For each candidate, face and amplitude: registration (rotation, mirror, shift, z offset) that maximises the mean
ZNCC over slices. Same search space for all.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402
from afmstruct.preprocess import Stack  # noqa: E402
from afmstruct.score import register  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs/simulacion.yaml"))
C, B = cfg["comparacion"], cfg["busqueda"]
OUT = ROOT / C["salida"]; OUT.mkdir(parents=True, exist_ok=True)
EXP = Stack.load(ROOT / "data/processed/pilas", C["experimento"])


def fit(args):
    name, face, amp = args
    d = np.load(OUT / name / face / f"df_A{amp:.2f}.npz")
    df, z = d["df"], d["z"]
    coarse = register(EXP.df_Hz, EXP.z_A, df[::1], z, angles=range(0, 360, B["paso_angulo_grueso"]))
    # pasada gruesa en z0: se submuestrea eligiendo solo desfases múltiplos del paso (se filtra dentro de register por rango)
    a0 = coarse.angle_deg
    fine_angles = np.arange(a0 - B["ventana_angulo_fina"], a0 + B["ventana_angulo_fina"] + 0.1, B["paso_angulo_fino"])
    fine = register(EXP.df_Hz, EXP.z_A, df, z, angles=fine_angles, mirrors=(coarse.mirror,))
    best = fine if fine.score >= coarse.score else coarse
    np.savez_compressed(OUT / name / face / f"registro_A{amp:.2f}.npz", sim=best.sim_matched, per=best.per_slice)
    return {"candidato": name, "cara": face, "amplitud_A": amp, "zncc_media": best.score,
            "zncc_min": best.per_slice.min(), "zncc_max": best.per_slice.max(), "angulo_grados": best.angle_deg,
            "espejo": best.mirror, "z_sonda_corte_cercano_A": float(z[0] + best.z0_index * (z[1] - z[0])),
            "planaridad_rms_A": float(d["rms"]), "planaridad_max_A": float(d["max"])}


def main():
    jobs = []
    for name, c in C["candidatos"].items():
        s, x0 = sim.embed(c["smiles"], cfg["semilla"])
        x, e = sim.xtb_optimize(s, x0, OUT / name / "xtb", cfg["hilos"], cfg["xtb"]["metodo"])
        print(name, "xTB E =", e, "Eh", flush=True)
        for face in cfg["registro"]["caras"]:
            y = sim.orient(s, x, face)
            sim.write_xyz(OUT / name / f"geometria_{face}.xyz", s, y, f"{name} {face} E_xtb={e}")
            stacks = sim.run_ppafm(s, y, OUT / name / face, cfg["ppafm"], cfg["hilos"])
            for amp, st in stacks.items():
                np.savez_compressed(OUT / name / face / f"df_A{amp:.2f}.npz", df=st.df_Hz, z=st.z_A,
                                    rms=st.planarity_rms_A, max=st.planarity_max_A)
                jobs.append((name, face, amp))
            print(name, face, "ppafm hecho; forma", st.df_Hz.shape, "z sonda", st.z_A[0].round(2), "a", st.z_A[-1].round(2), flush=True)
    with Pool(cfg["n_procesos"]) as p:
        rows = []
        for r in p.imap_unordered(fit, jobs):
            rows.append(r); print(r, flush=True)
    df = pd.DataFrame(rows).sort_values(["candidato", "zncc_media"], ascending=[True, False])
    df.to_csv(ROOT / C["tabla"], index=False, float_format="%.4g")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
