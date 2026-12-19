"""Amplitude and height calibration with the Δf(z) point spectra of molecule 4.

Usage: python -u scripts/p8_calibracion_curvas.py
Data: the curves of scan 748 over the molecule, minus the mean substrate curve (long-range background) and with zero
at each curve's far value. They are compared IN HERTZ, with no free scale, to the simulated Δf(z) (variant R = H) at the
same points. Free parameters: one height offset common to all points; the residual is reported for each face, tip and
amplitude. The positions of the points on the molecule come from the global registration pose of the stack and from
the shift measured between scans 731 and 748.
"""
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402
from afmstruct.graph import molecule_mask_stack  # noqa: E402
from afmstruct.io import read_gxsm  # noqa: E402
from afmstruct.preprocess import Stack  # noqa: E402
from afmstruct.score import apply_pose, log_stack, register  # noqa: E402
from afmstruct.vpdata import read_vpdata  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
C, P, B, ML, VP = cfg["calibracion_curvas"], cfg["ppafm"], cfg["busqueda"], cfg["metrica_local"], cfg["vpdata"]
RAW = ROOT / "data/raw/zenodo_18891055/MurchisonAcetonHRAFMMaps/M4"
BASE = ROOT / cfg["variantes"]["salida"] / C["variante"]
EXP = Stack.load(ROOT / "data/processed/pilas", "M4")
META = json.load(open(ROOT / "data/processed/pilas/M4_pila.json"))
X0, Y0 = META["bbox_px"]["win_x0_px"] + META["margen_px"], META["bbox_px"]["win_y0_px"] + META["margen_px"]
SIG = ML["log_sigma_A"] / EXP.dx_A
ZG = np.arange(0.0, C["z_max_sobre_el_cercano_A"] + 1e-9, C["paso_z_A"])           # altura sobre el punto más cercano
AMPS = np.linspace(C["amplitudes_A"]["min"], C["amplitudes_A"]["max"], C["amplitudes_A"]["n"])
plots.style()


def experimental():
    """Curvas sobre la molécula (Hz, fondo de sustrato restado), sus posiciones en la pila y el ruido entre rampas."""
    f748 = read_gxsm(RAW / "Cu111-Ar5x-748-Xp-McBSP-Freq.nc").data
    f731 = read_gxsm(RAW / "Cu111-Ar5x-731-Xp-McBSP-Freq.nc").data
    ys, xs = slice(92, 200), slice(48, 190)                                            # zona medida en los dos barridos
    prep = lambda a: ndi.gaussian_filter(a[ys, xs] - np.median(a[ys, xs]), 2)          # noqa: E731
    shift, _, _ = phase_cross_correlation(prep(f731), prep(f748), upsample_factor=10, normalization=None)
    cur = {}
    for f in sorted(glob.glob(str(RAW / "Cu111-Ar5x-748-VP*.vpdata"))):
        c = read_vpdata(f); d = c.data
        z, df = d["Zmon (Å)"].to_numpy(), d["McBSP Freq (Hz)"].to_numpy()
        far = np.median(df[z > z.max() - VP["lejos_A"]])
        ramps = []
        for a, b in (VP["rampa_bajada"], VP["rampa_subida"]):
            o = np.argsort(z[a:b]); ramps.append((z[a:b][o], ndi.gaussian_filter1d(df[a:b][o] - far, VP["suavizado_puntos"])))
        cur[c.meta["vp"]] = (c.meta, ramps)
    z_close = max(r[0][0].min() for _, r in cur.values()) + 0.02
    grid = z_close + ZG
    on = lambda vp, k: np.interp(grid, *cur[vp][1][k])                                 # noqa: E731
    sub = np.mean([[on(v, 0), on(v, 1)] for v in C["curvas_sustrato"]], axis=(0, 1))
    t = pd.read_csv(ROOT / "results/tables/p7_vpdata_M4.csv")
    mol = t[(t.scan == 748) & t.minimo_interior & t.dentro_de_la_pila].vp.tolist()
    E = np.array([(on(v, 0) + on(v, 1)) / 2 - sub for v in mol])
    hyst = np.sqrt(np.mean([(on(v, 0) - on(v, 1)) ** 2 for v in mol]))
    pos = np.array([[cur[v][0]["fila_px"] + shift[0] - Y0, cur[v][0]["col_px"] + shift[1] - X0] for v in mol])
    ny, nx = EXP.df_Hz.shape[1:]
    m = C["holgura_lateral_px"] + 2                      # el punto y su holgura deben caber en la ventana de la pila
    keep = (pos[:, 0] >= m) & (pos[:, 0] <= ny - 1 - m) & (pos[:, 1] >= m) & (pos[:, 1] <= nx - 1 - m)
    if (~keep).any():
        print("curvas fuera de la ventana de la pila, no usadas:", [v for v, k in zip(mol, keep) if not k], flush=True)
    mol = [v for v, k in zip(mol, keep) if k]
    hyst = np.sqrt(np.mean([(on(v, 0) - on(v, 1)) ** 2 for v in mol]))
    return mol, E[keep], pos[keep], float(hyst), z_close, shift


def pose(face):
    d = np.load(BASE / face / f"df_A{P['amplitudes_A'][1]:.2f}.npz")
    mask = molecule_mask_stack(EXP.df_Hz); e = log_stack(EXP.df_Hz, SIG); s = log_stack(d["df"], SIG)
    r = register(e, EXP.z_A, s, d["z"], range(0, 360, B["paso_angulo_grueso"]), mask=mask, z0_step=B["paso_z0_grueso"])
    fine = np.arange(r.angle_deg - B["ventana_angulo_fina"], r.angle_deg + B["ventana_angulo_fina"] + 0.1, B["paso_angulo_fino"])
    r2 = register(e, EXP.z_A, s, d["z"], fine, mirrors=(r.mirror,), mask=mask, z0_step=1)
    r = r2 if r2.score >= r.score else r
    r.sim_matched = None
    return face, r


def fit(args):
    face, reg, k, q, amp, E, pos = args
    d = np.load(BASE / face / "fino" / f"df_k{k}_q{q}_A{amp:.2f}.npz")
    ident = type("R", (), dict(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=reg.shift_px, z0_index=0))()
    rot = apply_pose(d["df"], d["z"], d["z"], ident, EXP.df_Hz.shape[1:])
    z = d["z"]; ny, nx = rot.shape[1:]
    D = C["desfases_z_A"]; offs = np.arange(D["min"], D["max"] + 1e-9, D["paso"])
    h = C["holgura_lateral_px"]

    def curves(shifts):
        out = []
        for (r0, c0), (dr, dc) in zip(pos, shifts):
            r_, c_ = int(round(r0 + dr)), int(round(c0 + dc))
            if not (1 <= r_ < ny - 1 and 1 <= c_ < nx - 1):
                return None
            out.append(rot[:, r_ - 1:r_ + 2, c_ - 1:c_ + 2].mean(axis=(1, 2)))
        return np.array(out)

    def best_offset(S):
        best = (np.inf, 0.0)
        for o in offs:
            zq = z[0] + o + ZG                         # la altura de sonda del punto experimental más cercano es z[0] + o
            if zq[0] < z[0] or zq[-1] > z[-1]:
                continue
            Sm = np.array([np.interp(zq, z, s) for s in S])
            rms = np.sqrt(np.mean((Sm - E) ** 2, axis=1))
            tot = float(np.sqrt(np.mean((Sm - E) ** 2)))      # criterio: rms global (antes se comparaba la media de rms por curva con el global)
            if tot < best[0]:
                best = (tot, float(o), rms, Sm)
        return best

    S = curves(np.zeros_like(pos))
    if S is None:
        return None
    b = best_offset(S)
    row = {"cara": face, "klat_N_m": k, "carga_e": q, "amplitud_A": float(amp), "rms_Hz": b[0], "desfase_z_A": b[1],
           "z_sonda_del_punto_cercano_A": float(z[0] + b[1]), "desfase_en_el_borde": bool(abs(b[1] - offs[0]) < 1e-6 or abs(b[1] - offs[-1]) < 1e-6)}
    # Variante con posición libre por punto (± holgura): cada punto elige el píxel que mejor ajusta, con el desfase ya fijado
    zq = z[0] + b[1] + ZG
    free = []
    for i, (r0, c0) in enumerate(pos):
        bi = np.inf
        for dr in range(-h, h + 1):
            for dc in range(-h, h + 1):
                r_, c_ = int(round(r0 + dr)), int(round(c0 + dc))
                if 1 <= r_ < ny - 1 and 1 <= c_ < nx - 1:
                    s = np.interp(zq, z, rot[:, r_ - 1:r_ + 2, c_ - 1:c_ + 2].mean(axis=(1, 2)))
                    bi = min(bi, float(np.mean((s - E[i]) ** 2)))
        free.append(bi)
    row["rms_Hz_posicion_libre"] = float(np.sqrt(np.mean(free)))
    return row, b[2], b[3]


def main():
    mol, E, pos, hyst, z_close, shift = experimental()
    print(f"{len(mol)} curvas sobre la molécula {mol}; desplazamiento 748→731 (fila, col) = {np.round(shift, 1)} px; "
          f"rms entre rampa de bajada y de subida = {hyst:.2f} Hz; rms de la señal = {np.sqrt(np.mean(E ** 2)):.2f} Hz", flush=True)
    with Pool(2) as p:
        poses = dict(p.map(pose, cfg["registro"]["caras"]))
    jobs = [(f, poses[f], k, q, a, E, pos) for f in poses for k, q in C["puntas"] for a in AMPS]
    with Pool(cfg["n_procesos"]) as p:
        res = [r for r in p.map(fit, jobs) if r is not None]
    t = pd.DataFrame([r[0] for r in res]).sort_values("rms_Hz")
    t["rms_histeresis_Hz"] = hyst; t["rms_senal_Hz"] = float(np.sqrt(np.mean(E ** 2)))
    t.to_csv(ROOT / C["tabla"], index=False, float_format="%.4g")
    ib = int(np.argmin([r[0]["rms_Hz"] for r in res])); best, rms_p, Sm = res[ib]
    pd.DataFrame({"vp": mol, "fila_pila": pos[:, 0], "col_pila": pos[:, 1], "rms_Hz": rms_p,
                  "min_exp_Hz": E.min(1), "min_sim_Hz": Sm.min(1),
                  "z_min_exp_A": ZG[E.argmin(1)], "z_min_sim_A": ZG[Sm.argmin(1)]}).to_csv(ROOT / C["tabla_puntos"], index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print(t.head(12).round(3).to_string(index=False))
    print("perfil del residuo frente a la amplitud (mínimo sobre el desfase), por cara y punta:")
    print(t.pivot_table(index="amplitud_A", columns=["cara", "klat_N_m", "carga_e"], values="rms_Hz").round(2).to_string())
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for (f, k, q), g in t.groupby(["cara", "klat_N_m", "carga_e"]):
        g = g.sort_values("amplitud_A")
        axs[0].plot(g.amplitud_A, g.rms_Hz, "o-", lw=1.5, ms=4, label=f"{f}, {k} N/m, {q} e", color=plots.ACCENT if f == "abajo" else plots.MUTED,
                    alpha={(0.5, 0.0): 1.0, (0.25, 0.0): 0.55, (0.5, -0.1): 0.3}.get((k, q), 0.5))
    axs[0].axhline(hyst, color="#d9534f", lw=1, ls="--"); axs[0].text(AMPS[-1], hyst, " histéresis entre rampas", color="#d9534f", fontsize=7, va="bottom", ha="right")
    axs[0].set(xlabel="amplitud de oscilación (Å)", ylabel="residuo rms (Hz)", title="Residuo frente a la amplitud", ylim=(0, None)); axs[0].legend(fontsize=6.5, frameon=False)
    cm = plt.get_cmap("Blues")
    for i in range(len(mol)):
        col = cm(0.35 + 0.6 * i / max(1, len(mol) - 1))
        axs[1].plot(ZG, E[i], color=col, lw=1.6); axs[1].plot(ZG, Sm[i], color=col, lw=1.0, ls="--")
    axs[1].set(xlabel="altura sobre el punto más cercano (Å)", ylabel="Δf (Hz), fondo de sustrato restado",
               title=f"Curvas medidas (continuo) y simuladas (trazos): {best['cara']}, {best['klat_N_m']} N/m, {best['carga_e']} e, A = {best['amplitud_A']:.1f} Å")
    fig.suptitle("scripts/p8_calibracion_curvas.py · configs/simulacion.yaml (calibracion_curvas) · variante R = H · comparación en Hz, sin escala libre", fontsize=7, color=plots.MUTED)
    fig.savefig(ROOT / C["figura"], dpi=95)
    print("FIN")


if __name__ == "__main__":
    main()
