"""Δf(z) and I(z) point spectra of molecule 4 (.vpdata files): position on the stack, height of the Δf minimum at each
point, and check of the current scale against the images.

Usage: python scripts/p7_vpdata_M4.py
Each file sweeps Z twice, slowly (approach and retract, 1000 points each); the minimum is estimated on both separately
and half their difference is given as the uncertainty.
"""
import glob
import json
import sys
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
from afmstruct import plots  # noqa: E402
from afmstruct.io import read_gxsm  # noqa: E402
from afmstruct.preprocess import Stack  # noqa: E402
from afmstruct.vpdata import read_vpdata  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))["vpdata"]
RAW = ROOT / "data/raw/zenodo_18891055/MurchisonAcetonHRAFMMaps/M4"
st = Stack.load(ROOT / "data/processed/pilas", "M4")
meta = json.load(open(ROOT / "data/processed/pilas/M4_pila.json"))
x0, y0 = meta["bbox_px"]["win_x0_px"] + meta["margen_px"], meta["bbox_px"]["win_y0_px"] + meta["margen_px"]
plots.style()


def zmin(z, f, smooth):
    """Mínimo de una rampa: suavizado gaussiano y parábola por los tres puntos alrededor del mínimo."""
    o = np.argsort(z); z, f = z[o], ndi.gaussian_filter1d(f[o], smooth)
    k = int(np.argmin(f))
    if k < 3 or k > len(z) - 4:
        return np.nan, f[k], False
    a, b, c = np.polyfit(z[k - 3:k + 4], f[k - 3:k + 4], 2)
    return -b / (2 * a), c - b * b / (4 * a), a > 0


rows, curves = [], {}
for f in sorted(glob.glob(str(RAW / "*.vpdata"))):
    c = read_vpdata(f); d = c.data
    z, df, cur = d["Zmon (Å)"].to_numpy(), d["McBSP Freq (Hz)"].to_numpy(), d["ADC0-I (pA)"].to_numpy()
    ramps = [slice(*cfg["rampa_bajada"]), slice(*cfg["rampa_subida"])]
    est = [zmin(z[r], df[r], cfg["suavizado_puntos"]) for r in ramps]
    far = np.median(df[z > z.max() - cfg["lejos_A"]]); i_far = np.median(cur[z > z.max() - cfg["lejos_A"]])
    zs = np.array([e[0] for e in est]); fm = np.array([e[1] for e in est])
    row, col = c.meta["fila_px"] - y0, c.meta["col_px"] - x0
    inside = 0 <= row < st.shape[1] and 0 <= col < st.shape[2]
    k0 = int(np.argmin(np.abs(st.z_A - cfg["z_comparacion_A"])))
    near = np.abs(z[ramps[0]] - st.z_A[k0]) < 0.05
    r = {"scan": c.meta["scan"], "vp": c.meta["vp"], "fila_marco": c.meta["fila_px"], "col_marco": c.meta["col_px"],
         "fila_pila": row, "col_pila": col, "dentro_de_la_pila": inside, "minimo_interior": bool(est[0][2] and est[1][2]),
         "z_min_A": np.nanmean(zs), "z_min_semidif_A": abs(zs[0] - zs[1]) / 2, "df_min_Hz": fm.mean() - far,
         "df_lejos_Hz": far, "I_lejos_pA": i_far, "I_cerca_pA": np.median(cur[z < z.min() + 0.3]) - i_far,
         "I_curva_a_z_comp_pA": np.median(cur[ramps[0]][near]) - i_far if near.any() else np.nan,
         "df_curva_a_z_comp_Hz": np.median(df[ramps[0]][near]) if near.any() else np.nan}
    if inside and st.current is not None:
        r["I_imagen_a_z_comp"] = float(st.current[k0, row - 1:row + 2, col - 1:col + 2].mean())
        r["df_imagen_a_z_comp_Hz"] = float(st.df_Hz[k0, row - 1:row + 2, col - 1:col + 2].mean())
    rows.append(r); curves[(r["scan"], r["vp"])] = (z[ramps[0]], df[ramps[0]] - far, cur[ramps[0]] - i_far)
t = pd.DataFrame(rows)
sy, sx = cfg["sitio_piloto_pila"]
t["dist_al_sitio_A"] = np.hypot(t.fila_pila - sy, t.col_pila - sx) * st.dx_A
t.to_csv(ROOT / "results/tables/p7_vpdata_M4.csv", index=False, float_format="%.5g")
pd.set_option("display.width", 250)
print(t.round(3).to_string(index=False))
ok = t.dentro_de_la_pila & t.I_imagen_a_z_comp.notna() & (t.I_curva_a_z_comp_pA.abs() > 2)
if ok.any():
    ratio = t[ok].I_curva_a_z_comp_pA / t[ok].I_imagen_a_z_comp
    print(f"razón corriente de la curva (pA) / valor de la imagen, en {ok.sum()} puntos con |I| > 2 pA: mediana {ratio.median():.0f}, intervalo {ratio.min():.0f}–{ratio.max():.0f}")
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
img = st.df_Hz[0]; axs[0].imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99)); axs[0].grid(False); axs[0].set_xticks([]); axs[0].set_yticks([])
m = t[t.dentro_de_la_pila]
axs[0].scatter(m.col_pila, m.fila_pila, s=60, fc="none", ec=plots.ACCENT, lw=1.6)
for r in m.itertuples():
    axs[0].annotate(f"{r.vp}", (r.col_pila, r.fila_pila), color="white", fontsize=8, xytext=(5, 4), textcoords="offset points")
axs[0].plot(sx, sy, "+", color="#d9534f", ms=14, mew=2); axs[0].set_title(f"M4, Z = {st.z_A[0]:.1f} Å · círculos: curvas del barrido 748 · cruz: sitio del piloto", fontsize=8)
cm = plt.get_cmap("Blues")
sel = m[m.minimo_interior].sort_values("z_min_A")
for i, r in enumerate(sel.itertuples()):
    z, f, c = curves[(r.scan, r.vp)]; o = np.argsort(z); col = cm(0.35 + 0.6 * i / max(1, len(sel) - 1))
    axs[1].plot(z[o], ndi.gaussian_filter1d(f[o], cfg["suavizado_puntos"]), color=col, lw=1.4)
    axs[1].annotate(f"{r.vp}", (r.z_min_A, r.df_min_Hz), fontsize=7, color=plots.INK, xytext=(0, -9), textcoords="offset points", ha="center")
    axs[2].plot(z[o], -ndi.gaussian_filter1d(c[o], cfg["suavizado_puntos"]), color=col, lw=1.4)
axs[1].set(xlim=(40.5, 46), xlabel="Z del piezo (Å)", ylabel="Δf − Δf lejos (Hz)", title="Δf(z) en los puntos con mínimo interior (número = curva)")
axs[2].set(xlim=(40.5, 46), yscale="log", ylim=(0.05, 40), xlabel="Z del piezo (Å)", ylabel="−(I − I lejos) (pA)", title="Corriente frente a z")
fig.suptitle("scripts/p7_vpdata_M4.py · configs/simulacion.yaml (vpdata) · rampa de bajada, suavizado gaussiano", fontsize=7, color=plots.MUTED)
fig.savefig(ROOT / "results/figures/p7_vpdata_M4.png", dpi=95)
