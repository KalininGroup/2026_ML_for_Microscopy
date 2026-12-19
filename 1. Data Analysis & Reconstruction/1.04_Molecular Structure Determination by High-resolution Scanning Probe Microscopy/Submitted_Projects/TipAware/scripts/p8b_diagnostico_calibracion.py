"""Diagnosis of the failed calibration: how does the simulated Δf(z) differ from the measured one?

Usage: python -u scripts/p8b_diagnostico_calibracion.py
Fits nothing that is used later. For each face, tip and amplitude it repeats the comparison of
`p8_calibracion_curvas.py` (same points, same pose, same common height offset) and adds:
  1. the residual if ONE global scale factor on the simulation is allowed (least squares, together with the offset);
  2. the mean measured and simulated curve against z, and their ratio in the far range (reach of the attraction).
If the residual drops below the threshold with the free scale, the magnitude is wrong (stiffness or sensor frequency,
global attraction); if not, the shape is wrong (reach), which points to an interaction the model lacks.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import p8_calibracion_curvas as m  # noqa: E402

D = m.cfg["diagnostico_calibracion"]
ZG, C, ROOT = m.ZG, m.C, m.ROOT


def diag(args):
    face, reg, k, q, amp, E, pos = args
    d = np.load(m.BASE / face / "fino" / f"df_k{k}_q{q}_A{amp:.2f}.npz")
    ident = type("R", (), dict(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=reg.shift_px, z0_index=0))()
    rot = m.apply_pose(d["df"], d["z"], d["z"], ident, m.EXP.df_Hz.shape[1:])
    z = d["z"]
    S = np.array([rot[:, int(round(r)) - 1:int(round(r)) + 2, int(round(c)) - 1:int(round(c)) + 2].mean(axis=(1, 2)) for r, c in pos])
    o_ = C["desfases_z_A"]; offs = np.arange(o_["min"], o_["max"] + 1e-9, o_["paso"])
    best = {"fijo": (np.inf,), "escala": (np.inf,)}
    for o in offs:
        zq = z[0] + o + ZG
        if zq[0] < z[0] or zq[-1] > z[-1]:
            continue
        Sm = np.array([np.interp(zq, z, s) for s in S])
        r1 = float(np.sqrt(np.mean((Sm - E) ** 2)))
        s = float((Sm * E).sum() / (Sm * Sm).sum())
        r2 = float(np.sqrt(np.mean((s * Sm - E) ** 2)))
        if r1 < best["fijo"][0]:
            best["fijo"] = (r1, float(o), Sm)
        if r2 < best["escala"][0]:
            best["escala"] = (r2, float(o), Sm, s)
    edge = lambda o: bool(abs(o - offs[0]) < 1e-6 or abs(o - offs[-1]) < 1e-6)  # noqa: E731
    row = {"cara": face, "klat_N_m": k, "carga_e": q, "amplitud_A": float(amp),
           "rms_Hz": best["fijo"][0], "desfase_z_A": best["fijo"][1],
           "rms_con_escala_Hz": best["escala"][0], "escala": best["escala"][3], "desfase_con_escala_z_A": best["escala"][1],
           "desfase_con_escala_en_el_borde": edge(best["escala"][1])}
    return row, best["fijo"][2], best["escala"][2] * best["escala"][3]


def main():
    mol, E, pos, hyst, z_close, shift = m.experimental()
    with Pool(2) as p:
        poses = dict(p.map(m.pose, m.cfg["registro"]["caras"]))
    jobs = [(f, poses[f], k, q, a, E, pos) for f in poses for k, q in C["puntas"] for a in m.AMPS]
    with Pool(D["n_procesos"]) as p:
        res = p.map(diag, jobs)
    t = pd.DataFrame([r[0] for r in res]); t["umbral_Hz"] = 2 * hyst
    t.sort_values("rms_Hz").to_csv(ROOT / D["tabla"], index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print(f"umbral (2 × histéresis) = {2 * hyst:.2f} Hz; rms de la señal = {np.sqrt(np.mean(E ** 2)):.2f} Hz")
    print("mejor amplitud por cara y punta, SIN escala y CON escala libre:")
    for key, g in t.groupby(["cara", "klat_N_m", "carga_e"]):
        a, b = g.loc[g.rms_Hz.idxmin()], g.loc[g.rms_con_escala_Hz.idxmin()]
        print(f"  {key}: sin escala {a.rms_Hz:.2f} Hz (A={a.amplitud_A:.1f}) | con escala {b.rms_con_escala_Hz:.2f} Hz "
              f"(A={b.amplitud_A:.1f}, escala={b.escala:.2f}, desfase={b.desfase_con_escala_z_A:+.2f} Å, borde={b.desfase_con_escala_en_el_borde})")
    print("residuo con escala libre frente a la amplitud:")
    print(t.pivot_table(index="amplitud_A", columns=["cara", "klat_N_m", "carga_e"], values="rms_con_escala_Hz").round(2).to_string())
    print("escala ajustada frente a la amplitud:")
    print(t.pivot_table(index="amplitud_A", columns=["cara", "klat_N_m", "carga_e"], values="escala").round(2).to_string())
    ib = int(np.argmin([r[0]["rms_Hz"] for r in res])); row, Sm, Ss = res[ib]
    ie = int(np.argmin([r[0]["rms_con_escala_Hz"] for r in res])); rowe, _, Sse = res[ie]
    prof = pd.DataFrame({"z_sobre_el_cercano_A": ZG, "medida_media_Hz": E.mean(0), "medida_min_Hz": E.min(0), "medida_max_Hz": E.max(0),
                         "simulada_media_Hz": Sm.mean(0), "simulada_mejor_escala_media_Hz": Sse.mean(0)})
    prof["cociente_medida_simulada"] = prof.medida_media_Hz / prof.simulada_media_Hz
    prof.to_csv(ROOT / D["tabla_perfil"], index=False, float_format="%.4g")
    a, b = D["cola_z_A"]; tail = (ZG >= a) & (ZG <= b)
    print(f"mejor sin escala: {row['cara']}, {row['klat_N_m']} N/m, {row['carga_e']} e, A={row['amplitud_A']:.1f} Å")
    print(f"  pozo medio: medida {E.mean(0).min():.2f} Hz a z={ZG[E.mean(0).argmin()]:.2f} Å; simulada {Sm.mean(0).min():.2f} Hz a z={ZG[Sm.mean(0).argmin()]:.2f} Å")
    print(f"  cola {a}–{b} Å: medida media {E[:, tail].mean():.2f} Hz, simulada {Sm[:, tail].mean():.2f} Hz, cociente {E[:, tail].mean() / Sm[:, tail].mean():.1f}")
    for zz in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        i = int(np.argmin(abs(ZG - zz)))
        print(f"    z={zz:.1f} Å: medida {E.mean(0)[i]:+.2f}  simulada {Sm.mean(0)[i]:+.2f}  cociente {E.mean(0)[i] / Sm.mean(0)[i]:.1f}")
    m.plots.style()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    axs[0].fill_between(ZG, E.min(0), E.max(0), color=m.plots.ACCENT, alpha=0.15, lw=0)
    axs[0].plot(ZG, E.mean(0), color=m.plots.ACCENT, lw=2, label="medida (media de 7 puntos; banda: mín–máx)")
    axs[0].plot(ZG, Sm.mean(0), color=m.plots.MUTED, lw=1.5, ls="--", label=f"simulada, sin escala (A = {row['amplitud_A']:.1f} Å)")
    axs[0].plot(ZG, Sse.mean(0), color="#d9534f", lw=1.2, ls=":", label=f"simulada × {rowe['escala']:.1f} (diagnóstico, A = {rowe['amplitud_A']:.1f} Å)")
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set(xlabel="altura sobre el punto más cercano (Å)", ylabel="Δf (Hz), fondo de sustrato restado", title="Curva media medida y simulada"); axs[0].legend(fontsize=7, frameon=False)
    for key, g in t.groupby(["cara", "klat_N_m", "carga_e"]):
        g = g.sort_values("amplitud_A"); col = m.plots.ACCENT if key[0] == "abajo" else m.plots.MUTED
        axs[1].plot(g.amplitud_A, g.rms_Hz, "-", color=col, lw=1, alpha=0.6)
        axs[1].plot(g.amplitud_A, g.rms_con_escala_Hz, ":", color=col, lw=1.5)
    axs[1].axhline(2 * hyst, color="#d9534f", lw=1, ls="--"); axs[1].text(m.AMPS[0], 2 * hyst, "umbral: 2 × histéresis", color="#d9534f", fontsize=7, va="bottom")
    axs[1].set(xlabel="amplitud de oscilación (Å)", ylabel="residuo rms (Hz)", title="Residuo: sin escala (continuo) y con escala libre (puntos)", ylim=(0, None))
    fig.suptitle("scripts/p8b_diagnostico_calibracion.py · configs/simulacion.yaml (diagnostico_calibracion, calibracion_curvas) · variante R = H", fontsize=7, color=m.plots.MUTED)
    fig.savefig(ROOT / D["figura"], dpi=95)
    print("FIN")


if __name__ == "__main__":
    main()
