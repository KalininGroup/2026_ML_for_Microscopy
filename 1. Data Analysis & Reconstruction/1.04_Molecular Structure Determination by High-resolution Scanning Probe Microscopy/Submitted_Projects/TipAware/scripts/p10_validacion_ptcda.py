"""Validation on a known molecule: does the method rank PTCDA first?

Usage: python -u scripts/p10_validacion_ptcda.py
Data: constant-height Δf image of PTCDA on Ag(111) (scan 1342), from the organisers' BNL Box zip; read without
extracting. The measured window is the pixels with Topo = z_setpoint; it is cropped and resampled to the simulation step.
Candidates: PTCDA, four decoys of its size and family (`candidatos_nuevos`) and the 19 candidates of the decoy test
(simulations already in `senuelos.salida`). Same search space for all: 2 faces × ppafm amplitudes (peak to peak) ×
mirror × free rotation (coarse and refined) × height; metric: local ZNCC (−LoG + molecule mask).
Acceptance criterion fixed before running (top 3).
"""
import io
import sys
import tempfile
import zipfile
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage as ndi

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots, simulate as sim  # noqa: E402
from afmstruct.graph import molecule_mask_stack  # noqa: E402
from afmstruct.io import read_gxsm  # noqa: E402
from afmstruct.score import log_stack, register  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
V, P, B, ML, S = cfg["validacion_ptcda"], cfg["ppafm"], cfg["busqueda"], cfg["metrica_local"], cfg["senuelos"]
OUT = ROOT / V["salida"]; OUT.mkdir(parents=True, exist_ok=True)


def zip_path():
    for p in (ROOT / "data/raw/bnlbox_2026" / V["zip"], ROOT / V["zip"]):
        if p.exists():
            return p
    raise SystemExit("no encuentro el zip de BNL Box")


def experiment():
    z = zipfile.ZipFile(zip_path())
    with tempfile.TemporaryDirectory() as d:
        arrs = {}
        for ch, suf in (("freq", "-Xp-McBSP-Freq.nc"), ("topo", "-M-Xp-Topo.nc")):
            f = Path(d) / (V["barrido"] + suf); f.write_bytes(z.read(f"{V['carpeta']}/{V['barrido']}{suf}"))
            arrs[ch] = read_gxsm(f)
    F, T, meta = np.asarray(arrs["freq"].data, float), np.asarray(arrs["topo"].data, float), arrs["freq"].meta
    m = np.abs(T - meta["z_setpoint_A"]) < V["tolerancia_topo_A"]
    lab, n = ndi.label(m); big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)   # la ventana: la mayor región conexa
    ys, xs = np.nonzero(big); g = V["margen_ventana_px"]
    crop = F[ys.min() + g:ys.max() - g + 1, xs.min() + g:xs.max() - g + 1]
    zoom = meta["dx_A"] / P["paso_xy_A"]
    crop = ndi.zoom(crop, zoom, order=1)
    print(f"ventana {ys.min()}–{ys.max()} × {xs.min()}–{xs.max()} px (relleno {big.sum() / ((np.ptp(ys) + 1) * (np.ptp(xs) + 1)):.2f}); "
          f"recorte remuestreado {crop.shape} con paso {P['paso_xy_A']:.4f} Å (zoom {zoom:.3f}); z_setpoint {meta['z_setpoint_A']} Å", flush=True)
    return crop[None], np.array([0.0])


EXP, ZEXP = experiment()
MASK = molecule_mask_stack(EXP, min_slices=V["min_cortes_mascara"])
if MASK.sum() == 0:
    raise SystemExit("máscara de la molécula vacía")
SIG = ML["log_sigma_A"] / P["paso_xy_A"]
ELOG = log_stack(EXP, SIG)


def simulate(name):
    d = OUT / name; amps = P["amplitudes_A"]
    if not all((d / f / f"df_A{a:.2f}.npz").exists() for f in cfg["registro"]["caras"] for a in amps):
        s, x0 = sim.embed(V["candidatos_nuevos"][name], cfg["semilla"])
        x, e = sim.xtb_optimize(s, x0, d / "xtb", 2, cfg["xtb"]["metodo"])
        for face in cfg["registro"]["caras"]:
            y = sim.orient(s, x, face)
            sim.write_xyz(d / f"geometria_{face}.xyz", s, y, f"{name} {face} E_xtb={e}")
            for amp, st in sim.run_ppafm(s, y, d / face, P, 2).items():
                np.savez_compressed(d / face / f"df_A{amp:.2f}.npz", df=st.df_Hz, z=st.z_A)
    return name


def fit(args):
    name, base, face, amp = args
    d = np.load(base / name / face / f"df_A{amp:.2f}.npz")
    s = log_stack(d["df"], SIG)
    r = register(ELOG, ZEXP, s, d["z"], range(0, 360, B["paso_angulo_grueso"]), mask=MASK, z0_step=B["paso_z0_grueso"])
    fine = np.arange(r.angle_deg - B["ventana_angulo_fina"], r.angle_deg + B["ventana_angulo_fina"] + 0.1, B["paso_angulo_fino"])
    r2 = register(ELOG, ZEXP, s, d["z"], fine, mirrors=(r.mirror,), mask=MASK, z0_step=1)
    r = r2 if r2.score >= r.score else r
    return {"candidato": name, "cara": face, "amplitud_A": float(amp), "zncc_local": float(r.score), "angulo_deg": r.angle_deg,
            "espejo": bool(r.mirror), "z_sim_A": float(d["z"][r.z0_index]), "z0_en_borde": bool(r.z0_index in (0, len(d["z"]) - 1))}


def main():
    new = list(V["candidatos_nuevos"])
    with Pool(V["n_procesos"]) as p:
        list(p.imap(simulate, new))
    print("simulaciones nuevas listas", flush=True)
    old = list(S["candidatos"])
    jobs = [(n, OUT, f, a) for n in new for f in cfg["registro"]["caras"] for a in P["amplitudes_A"]]
    jobs += [(n, ROOT / S["salida"], f, a) for n in old for f in cfg["registro"]["caras"] for a in P["amplitudes_A"]]
    with Pool(V["n_procesos"]) as p:
        rows = list(p.imap_unordered(fit, jobs, chunksize=2))
    t = pd.DataFrame(rows).sort_values(["candidato", "cara", "amplitud_A"]); t.to_csv(ROOT / V["tabla"], index=False, float_format="%.4g")
    obj = V["objetivo"]
    res = t.groupby("candidato").zncc_local.max().rename("zncc_local_max").to_frame()
    inst = cfg["amplitud_instrumento_fila_ppafm_A"]
    res["zncc_local_A_instrumento"] = t[np.isclose(t.amplitud_A, inst)].groupby("candidato").zncc_local.max()
    res["familia_PTCDA"] = res.index.isin(new)
    for c in ("zncc_local_max", "zncc_local_A_instrumento"):
        res[f"puesto_{c}"] = res[c].rank(ascending=False, method="min").astype(int)
    res = res.sort_values("zncc_local_max", ascending=False); res.to_csv(ROOT / V["tabla_resumen"], float_format="%.4g")
    pd.set_option("display.width", 200); print(res.round(3).to_string())
    for c in ("zncc_local_max", "zncc_local_A_instrumento"):
        k = int(res.loc[obj, f"puesto_{c}"]); dec = res[c].drop(obj)
        print(f"{c}: PTCDA {res.loc[obj, c]:.3f}, puesto {k} de {len(res)}; mejor señuelo {dec.max():.3f} ({dec.idxmax()}); "
              f"cumple (puesto ≤ {V['rango_aceptacion']}): {k <= V['rango_aceptacion']}")
    print("filas con la altura en el borde de la pila simulada:", int(t.z0_en_borde.sum()), "de", len(t))
    plots.style()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1.4]})
    axs[0].imshow(EXP[0], cmap="gray"); axs[0].set_title("Δf medido, PTCDA/Ag(111), barrido 1342", fontsize=9); axs[0].axis("off")
    o = res.sort_values("zncc_local_max", ascending=False)
    cols = [plots.ACCENT if n == obj else ("#f0ad4e" if f else plots.MUTED) for n, f in zip(o.index, o.familia_PTCDA)]
    axs[1].barh(range(len(o)), o.zncc_local_max, color=cols); axs[1].set_yticks(range(len(o))); axs[1].set_yticklabels(o.index, fontsize=7)
    axs[1].invert_yaxis(); axs[1].set_xlabel("ZNCC local (mejor de 2 caras × 3 amplitudes)"); axs[1].set_title("azul: PTCDA; naranja: señuelos de su familia", fontsize=9)
    fig.suptitle("scripts/p10_validacion_ptcda.py · configs/simulacion.yaml (validacion_ptcda, ppafm, busqueda) · datos: BNL Box, PTCDA", fontsize=7, color=plots.MUTED)
    fig.tight_layout(); fig.savefig(ROOT / V["figura"], dpi=95)
    print("FIN")


if __name__ == "__main__":
    main()
