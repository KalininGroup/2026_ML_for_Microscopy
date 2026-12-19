"""Variants of molecule 4 at the studied site (one R from the library at a time) and the signal available to tell
them apart: difference between their simulated images in a crop around the site, in units of the measured noise.

Usage: python -u scripts/p2_variantes_sitio.py [configs/simulacion.yaml]
All variants are superposed on the skeleton of R = H and simulated in the same box, so their images are comparable
pixel by pixel. One conformer per group (fixed seed): rotamers are left out and this is stated. The computed
difference assumes known registration, height and amplitude: it is an upper bound on what can be distinguished.
"""
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
BLOQUE = sys.argv[sys.argv.index("--bloque") + 1] if "--bloque" in sys.argv else ""   # E1: p. ej. «_M1»
V = cfg["variantes" + BLOQUE]
VAL = yaml.safe_load(open(ROOT / "configs/validacion.yaml"))
GROUPS, GSMI = VAL["biblioteca_R"], VAL["smiles_R"]
INDEP = "--independiente" in sys.argv or "--semilla" in sys.argv   # confórmeros independientes del mismo enantiómero
# B2 (16-12): `--semilla N` genera otro juego independiente con esa semilla en <salida>_c<N> (sufijo _c<N> en las tablas)
SEED_EXTRA = int(sys.argv[sys.argv.index("--semilla") + 1]) if "--semilla" in sys.argv else None
MAIN = ROOT / V["salida"]
if SEED_EXTRA is not None:
    OUT, SUF = ROOT / f"{V['salida']}_c{SEED_EXTRA}", f"_c{SEED_EXTRA}"
else:
    OUT = ROOT / (V["independiente"]["salida"] if INDEP else V["salida"])
    SUF = "_indep" if INDEP else ""
OUT.mkdir(parents=True, exist_ok=True)
SEED_INDEP = SEED_EXTRA if SEED_EXTRA is not None else V["independiente"]["semilla"]
P = cfg["ppafm"]
COMBO = [(P["klat_N_m"], P["charge"])]
REF_SMI = sim.substitute(V["smiles_con_R"], V["sitio"], "[H]")


def geometry(args):
    """xTB de una variante. Si se pasa la geometría optimizada de la referencia (R = H), el confórmero inicial
    se construye sobre ese esqueleto, para que todas las variantes compartan la conformación del núcleo."""
    group, ref_x = args
    smi = sim.substitute(V["smiles_con_R"], V["sitio"], GSMI[group])
    if ref_x is None:
        s, x0 = sim.embed(smi, cfg["semilla"])
    else:                       # mismo enantiómero que la referencia; sobre su esqueleto, o confórmero independiente
        smi, s, x0 = sim.embed_same_enantiomer(smi, REF_SMI, ref_x, SEED_INDEP if INDEP else cfg["semilla"],
                                               on_core=not INDEP)
    x, e = sim.xtb_optimize(s, x0, OUT / group / "xtb", 1, cfg["xtb"]["metodo"])
    return group, smi, s, x, e, sim.xtb_charges(OUT / group / "xtb")


def simulate(args):
    group, face, s, y, q, box = args
    d = OUT / group / face
    stacks, lo = sim.run_ppafm_grid(s, y, q, d, P, COMBO, 2, box=box)
    for (k, qq, a), st in stacks.items():
        np.savez_compressed(d / f"df_A{a:.2f}.npz", df=st.df_Hz, z=st.z_A, lo=lo)
    return group, face


def main():
    if INDEP:                                                       # la referencia es la de la corrida principal
        ref_s, ref_x = sim.read_xyz(MAIN / "H" / "xtb" / "xtbopt.xyz")
        geos, todo = {}, GROUPS
    else:
        g, smi, ref_s, ref_x, e, q = geometry(("H", None))
        geos, todo = {"H": (smi, ref_s, ref_x, e, q)}, [g for g in GROUPS if g != "H"]
    ref_smi = REF_SMI
    with Pool(min(len(GROUPS), cfg["n_procesos"])) as p:
        for g, smi, s_, x_, e, q in p.map(geometry, [(g, ref_x) for g in todo]):
            geos[g] = (smi, s_, x_, e, q)
    rows, jobs, site_xy = [], [], {}
    for face in cfg["registro"]["caras"]:
        ref_y = sim.orient(ref_s, ref_x, face)
        m = P["margen_A"] + V["margen_extra_A"]
        box = (ref_y[:, :2].min(0) - m, ref_y[:, :2].max(0) + m)
        for g in GROUPS:
            smi, s, x, e, q = geos[g]
            y, rmsd, match = sim.align_to_reference(s, x, smi, ref_s, ref_y, ref_smi)
            heavy = np.array([a != "H" for a in s])
            new = np.setdiff1d(np.where(heavy)[0], match)                     # átomos pesados del sustituyente
            rows.append({"grupo": g, "cara": face, "smiles": smi, "E_xtb_Eh": e, "rmsd_esqueleto_A": rmsd,
                         "mano_esqueleto": str(sim.core_handedness(REF_SMI, x, match)),
                         "z_max_sustituyente_A": float(y[new, 2].max()) if len(new) else np.nan,
                         "z_min_sustituyente_A": float(y[new, 2].min()) if len(new) else np.nan,
                         "z_max_H_A": float(y[~heavy, 2].max()), "n_atomos": len(s)})
            sim.write_xyz(OUT / g / f"geometria_{face}.xyz", s, y, f"{g} {face}")
            jobs.append((g, face, s, y, q, box))
            if len(new):
                # átomo del esqueleto unido al sustituyente: el más cercano al primer átomo nuevo
                d_new = np.linalg.norm(y[new][:, None] - y[match][None], axis=2)      # sustituyente × esqueleto
                i_new, i_core = np.unravel_index(np.argmin(d_new), d_new.shape)      # el par enlazado es el más próximo
                first, anchor = new[i_new], match[i_core]
                site_xy[face] = (y[anchor, :2] + 0.8 * (y[first, :2] - y[anchor, :2])) - box[0]
    pd.DataFrame(rows).to_csv(ROOT / V["tabla_geometria"].replace(".csv", SUF + ".csv"), index=False, float_format="%.6g")
    with Pool(max(1, cfg["n_procesos"] // 2)) as p:
        for g, face in p.imap_unordered(simulate, jobs):
            print("simulada", g, face, flush=True)
    # Diferencias por pares en el recorte del sitio
    out = []
    r = int(round(V["recorte_radio_A"] / P["paso_xy_A"]))
    for face in cfg["registro"]["caras"]:
        cx, cy = (site_xy[face] / P["paso_xy_A"]).round().astype(int)
        for a in P["amplitudes_A"]:
            st = {g: np.load(OUT / g / face / f"df_A{a:.2f}.npz") for g in GROUPS}
            z = st["H"]["z"]
            win = (z >= V["ventana_z_sonda_A"][0]) & (z <= V["ventana_z_sonda_A"][1])
            crop = {g: st[g]["df"][:, max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] for g in GROUPS}
            for g1, g2 in itertools.combinations(GROUPS, 2):
                d = crop[g1] - crop[g2]
                rms_z = np.sqrt((d ** 2).mean(axis=(1, 2)))
                snr_stack = float(np.sqrt((d[win] ** 2).sum()) / V["ruido_Hz"])          # √(Σ Δ²)/σ sobre la ventana útil
                out.append({"cara": face, "amplitud_A": a, "R1": g1, "R2": g2, "rms_max_Hz": float(rms_z[win].max()),
                            "z_sonda_del_max_A": float(z[win][np.argmax(rms_z[win])]),
                            "rms_medio_ventana_Hz": float(rms_z[win].mean()), "senal_ruido_pila": snr_stack,
                            "n_pixeles_recorte": int(d.shape[1] * d.shape[2]), "n_cortes_ventana": int(win.sum())})
    t = pd.DataFrame(out)
    t.to_csv(ROOT / V["tabla_pares"].replace(".csv", SUF + ".csv"), index=False, float_format="%.4g")
    piv = t[(t.amplitud_A == P["amplitudes_A"][1])].groupby(["R1", "R2"]).rms_max_Hz.min().unstack()
    print("RMS máximo (Hz) de la diferencia en el recorte, A intermedia, la peor de las dos caras; ruido =", V["ruido_Hz"])
    print(piv.round(2).to_string())
    print(pd.DataFrame(rows)[["grupo", "cara", "mano_esqueleto", "rmsd_esqueleto_A", "z_max_sustituyente_A", "E_xtb_Eh"]].round(3).to_string(index=False))
    print("FIN")


if __name__ == "__main__":
    main()
