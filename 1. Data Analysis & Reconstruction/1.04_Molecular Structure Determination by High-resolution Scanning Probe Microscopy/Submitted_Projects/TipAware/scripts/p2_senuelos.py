"""Target molecule against decoy molecules, with two metrics: full-window ZNCC and local ZNCC
(Laplacian-of-Gaussian filter + molecule mask). Exploratory; it does not rank real candidates.

Usage: python -u scripts/p2_senuelos.py [configs/simulacion.yaml]
Resumable: reuses the simulations and fits already written in `senuelos.salida`.
Same search space for all: 2 faces × amplitudes × mirror × free rotation (coarse and refined) × z offset.
v2 (16 Dec 2026): the silhouette-based rotation restriction of v1 was removed; code review showed it excluded the
optimal orientation of the target (the noise-free simulation mask was inflated).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402
from afmstruct.graph import molecule_mask_stack  # noqa: E402
from afmstruct.preprocess import Stack  # noqa: E402
from afmstruct.score import log_stack, register  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs/simulacion.yaml"))
S, ML, B = cfg["senuelos"], cfg["metrica_local"], cfg["busqueda"]
OUT = ROOT / S["salida"]; OUT.mkdir(parents=True, exist_ok=True)
EXP = Stack.load(ROOT / "data/processed/pilas", S["experimento"])
EXP_MASK = molecule_mask_stack(EXP.df_Hz)
SIG = ML["log_sigma_A"] / EXP.dx_A
EXP_LOG = log_stack(EXP.df_Hz, SIG)


def simulate(name):
    """xTB + ppafm para las dos caras. Devuelve la lista de trabajos (nombre, cara, amplitud)."""
    jobs, d = [], OUT / name
    amps = cfg["ppafm"]["amplitudes_A"]
    if not all((d / f / f"df_A{a:.2f}.npz").exists() for f in cfg["registro"]["caras"] for a in amps):
        s, x0 = sim.embed(S["candidatos"][name], cfg["semilla"])
        x, e = sim.xtb_optimize(s, x0, d / "xtb", 2, cfg["xtb"]["metodo"])
        for face in cfg["registro"]["caras"]:
            y = sim.orient(s, x, face)
            sim.write_xyz(d / f"geometria_{face}.xyz", s, y, f"{name} {face} E_xtb={e}")
            for amp, st in sim.run_ppafm(s, y, d / face, cfg["ppafm"], 2).items():
                np.savez_compressed(d / face / f"df_A{amp:.2f}.npz", df=st.df_Hz, z=st.z_A, rms=st.planarity_rms_A,
                                    max=st.planarity_max_A, e_xtb=e)
    return [(name, f, a) for f in cfg["registro"]["caras"] for a in amps]


def fit(args):
    name, face, amp = args
    cache = OUT / name / face / f"ajuste_A{amp:.2f}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    d = np.load(OUT / name / face / f"df_A{amp:.2f}.npz")
    df, z = d["df"], d["z"]
    dflog = log_stack(df, SIG)
    row = {"candidato": name, "cara": face, "amplitud_A": float(amp), "planaridad_max_A": float(d["max"]),
           "n_cortes_sim": int(len(z))}
    best = {"completa": None, "local": None}
    coarse = range(0, 360, B["paso_angulo_grueso"])
    for key, e, s_, mask in (("completa", EXP.df_Hz, df, None), ("local", EXP_LOG, dflog, EXP_MASK)):
        r = register(e, EXP.z_A, s_, z, coarse, mask=mask, z0_step=B["paso_z0_grueso"])       # giro libre, dos espejos
        fine = np.arange(r.angle_deg - B["ventana_angulo_fina"], r.angle_deg + B["ventana_angulo_fina"] + 0.1,
                         B["paso_angulo_fino"])
        r2 = register(e, EXP.z_A, s_, z, fine, mirrors=(r.mirror,), mask=mask, z0_step=1)      # afinado en ángulo y en z
        best[key] = (r2 if r2.score >= r.score else r, float("nan"))
    for key, (r, overlap) in best.items():
        row.update({f"zncc_{key}": r.score, f"zncc_{key}_min_corte": float(r.per_slice.min()),
                    f"angulo_{key}": r.angle_deg, f"espejo_{key}": r.mirror, f"z0_indice_{key}": r.z0_index,
                    f"z0_en_borde_{key}": bool(r.z0_index >= len(z) - int(round((EXP.z_A[-1] - EXP.z_A[0]) / (z[1] - z[0]))) - 2),
                    f"por_corte_{key}": [round(float(v), 4) for v in r.per_slice]})
    np.savez_compressed(OUT / name / face / f"registro_local_A{amp:.2f}.npz", sim=best["local"][0].sim_matched)
    cache.write_text(json.dumps(row))
    return row


def main():
    names = list(S["candidatos"])
    with Pool(cfg["n_procesos"]) as p:
        jobs = [j for js in p.imap(simulate, names) for j in js]
        print(f"simulaciones listas: {len(jobs)} combinaciones", flush=True)
        rows = []
        for r in p.imap_unordered(fit, jobs, chunksize=1):
            rows.append(r)
            print(r["candidato"], r["cara"], r["amplitud_A"], "completa %.3f local %.3f" % (r["zncc_completa"], r["zncc_local"]), flush=True)
    t = pd.DataFrame(rows)
    t.drop(columns=[c for c in t if c.startswith("por_corte")]).to_csv(ROOT / S["tabla"], index=False, float_format="%.4g")
    res = t.groupby("candidato").agg(zncc_completa=("zncc_completa", "max"), zncc_local=("zncc_local", "max"),
                                     planaridad_max_A=("planaridad_max_A", "first"),
                                     ).reset_index()
    obj = S["objetivo"]
    for key in ("zncc_completa", "zncc_local"):
        dec = res[res.candidato != obj][key]
        v = float(res[res.candidato == obj][key].iloc[0])
        res[f"rango_{key}"] = res[key].rank(ascending=False).astype(int)
        print(f"{key}: objetivo {v:.3f} | señuelos: mediana {dec.median():.3f}, máx {dec.max():.3f} | "
              f"señuelos por debajo del objetivo: {(dec < v).sum()} de {len(dec)}", flush=True)
    res.sort_values("zncc_local", ascending=False).to_csv(ROOT / S["tabla_resumen"], index=False, float_format="%.4g")
    print(res.sort_values("zncc_local", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
