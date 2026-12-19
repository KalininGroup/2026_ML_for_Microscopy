"""Simulation of H2Pc and TOAT and placement of their structure on the measured stack.

Usage: python -u scripts/p12_registro_conocidas.py
Same method as the decoy test and the PTCDA validation: ppafm (0.5 N/m uncharged tip, three peak-to-peak amplitudes,
two faces), local ZNCC (−LoG + mask), coarse and refined free rotation, mirror, height. The measured stack is
resampled to the simulation step. Besides the best pose, the best distinct pose is kept (other mirror, or rotation
differing by more than `distintas_si_angulo_difiere_grados`), for a pre-set robustness criterion.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage as ndi

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402
from afmstruct.graph import molecule_mask_stack  # noqa: E402
from afmstruct.preprocess import Stack  # noqa: E402
from afmstruct.score import log_stack, register  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
R, A, P, B, ML = cfg["conocidas_registro"], cfg["conocidas_atomos"], cfg["ppafm"], cfg["busqueda"], cfg["metrica_local"]
OUT = ROOT / R["salida"]; OUT.mkdir(parents=True, exist_ok=True)
SIG = ML["log_sigma_A"] / P["paso_xy_A"]


def experiment(mol):
    st = Stack.load(ROOT / R["pilas"], R["carpetas"][mol])
    zoom = st.dx_A / P["paso_xy_A"]
    df = np.stack([ndi.zoom(s, zoom, order=1) for s in st.df_Hz])
    return df, st.z_A, zoom


def simulate(args):
    mol, face = args
    d = OUT / mol / face
    if not all((d / f"df_A{a:.2f}.npz").exists() for a in P["amplitudes_A"]):
        s, x0 = sim.embed(A["moleculas"][mol]["smiles"], cfg["semilla"])
        x, e = sim.xtb_optimize(s, x0, OUT / mol / f"xtb_{face}", 2, cfg["xtb"]["metodo"])
        y = sim.orient(s, x, face)
        sim.write_xyz(OUT / mol / f"geometria_{face}.xyz", s, y, f"{mol} {face}")
        for amp, stk in sim.run_ppafm(s, y, d, P, 2).items():
            np.savez_compressed(d / f"df_A{amp:.2f}.npz", df=stk.df_Hz, z=stk.z_A)
    return mol, face


def fit(args):
    mol, face, amp, elog, zexp, mask = args
    d = np.load(OUT / mol / face / f"df_A{amp:.2f}.npz")
    s = log_stack(d["df"], SIG)
    rows = []
    for mirror in (False, True):
        r = register(elog, zexp, s, d["z"], range(0, 360, B["paso_angulo_grueso"]), mirrors=(mirror,), mask=mask, z0_step=B["paso_z0_grueso"])
        cand = [r]
        # mejor giro lejos del primero, con el mismo espejo (otra orientación)
        far = [a for a in range(0, 360, B["paso_angulo_grueso"]) if min(abs(a - r.angle_deg) % 360, 360 - abs(a - r.angle_deg) % 360) > R["distintas_si_angulo_difiere_grados"]]
        cand.append(register(elog, zexp, s, d["z"], far, mirrors=(mirror,), mask=mask, z0_step=B["paso_z0_grueso"]))
        for c in cand:
            fine = np.arange(c.angle_deg - B["ventana_angulo_fina"], c.angle_deg + B["ventana_angulo_fina"] + 0.1, B["paso_angulo_fino"])
            c2 = register(elog, zexp, s, d["z"], fine, mirrors=(mirror,), mask=mask, z0_step=1)
            c = c2 if c2.score >= c.score else c
            rows.append({"molecula": mol, "cara": face, "amplitud_A": amp, "espejo": c.mirror, "angulo": c.angle_deg,
                         "z0_indice": c.z0_index, "desplazamiento_px": list(map(int, c.shift_px)), "zncc_local": c.score})
    return rows


def main():
    jobs = [(m, f) for m in R["carpetas"] for f in cfg["registro"]["caras"]]
    with Pool(2) as p:          # servidor compartido: ORCA (8) y p10b (4) ya corren; tope del proyecto 16 (D10)
        list(p.imap_unordered(simulate, jobs))
    fits = []
    for mol in R["carpetas"]:
        df, z, zoom = experiment(mol)
        mask = molecule_mask_stack(df, k=4.0, min_slices=1)
        elog = log_stack(df, SIG)
        print(mol, "pila remuestreada", df.shape, f"zoom {zoom:.3f}", "máscara", int(mask.sum()), "px", flush=True)
        np.savez_compressed(OUT / mol / "experimento_remuestreado.npz", df=df, z=z, mask=mask)
        fits += [(mol, f, a, elog, z, mask) for f in cfg["registro"]["caras"] for a in P["amplitudes_A"]]
    with Pool(2) as p:
        rows = [r for rs in p.map(fit, fits) for r in rs]
    t = pd.DataFrame(rows).sort_values(["molecula", "zncc_local"], ascending=[True, False])
    t.to_csv(ROOT / R["tabla"], index=False, float_format="%.4g")
    poses = {}
    for mol, g in t.groupby("molecula"):
        best = g.iloc[0]
        dist = g[(g.espejo != best.espejo) | (g.angulo.sub(best.angulo).abs().mod(360).apply(lambda v: min(v, 360 - v)) > R["distintas_si_angulo_difiere_grados"])]
        poses[mol] = {"mejor": best.to_dict(), "mejor_distinta": dist.iloc[0].to_dict() if len(dist) else None}
        print(mol, "mejor:", best.cara, best.amplitud_A, "espejo", best.espejo, "ángulo", best.angulo, f"ZNCC {best.zncc_local:.3f}",
              "| mejor distinta:", (f"{dist.iloc[0].cara} espejo {dist.iloc[0].espejo} ángulo {dist.iloc[0].angulo} ZNCC {dist.iloc[0].zncc_local:.3f}" if len(dist) else "—"), flush=True)
    (ROOT / R["poses"]).write_text(json.dumps(poses, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("FIN")


if __name__ == "__main__":
    main()
