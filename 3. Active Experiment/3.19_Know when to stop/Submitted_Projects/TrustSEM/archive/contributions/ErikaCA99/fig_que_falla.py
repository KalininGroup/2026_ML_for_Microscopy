"""Figura 'que falla': B (bse_low) prediccion vs verdad por region, evaluacion EXTERNA.
Datos: benchmark/results/reproduccion/tabla_regiones.csv (columnas verdad_pct, B_baja_pct, B_baja_err_pp).
Uso: python fig_que_falla.py --tabla RUTA/tabla_regiones.csv --processed RUTA/processed --salida fig_que_falla.png
Solo descriptiva: no se ajusta ningun metodo con esto."""
import argparse, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--tabla", required=True); ap.add_argument("--processed", default=None)
ap.add_argument("--salida", default="fig_que_falla.png"); a = ap.parse_args()

rows = list(csv.DictReader(open(a.tabla, encoding="utf-8")))
V = np.array([float(r["verdad_pct"]) for r in rows]); B = np.array([float(r["B_baja_pct"]) for r in rows])
E = np.array([float(r["B_baja_err_pp"]) for r in rows])
SP = [r["especimen"] for r in rows]; AU = [r["aumento"] for r in rows]; AT = [r["ataque"] for r in rows]
col = {"AsCast": "#d62728", "Q980_0h_WC": "#1f77b4", "Q980_9h_AC": "#2ca02c"}
nombres = {"AsCast": "AsCast", "Q980_0h_WC": "Q980_0h_WC", "Q980_9h_AC": "Q980_9h_AC"}
r_corr = float(np.corrcoef(V, B)[0, 1])
signed = B - V                      # >0: B sobreestima; <0: subestima
assert np.allclose(np.abs(signed), E, atol=0.15), np.abs(np.abs(signed) - E).max()

has_img = a.processed is not None
fig, ax = plt.subplots(1, 3 if has_img else 2, figsize=(19 if has_img else 13, 5.8),
                       gridspec_kw={"width_ratios": [1, 1.25, 0.9] if has_img else [1, 1.25]})
# --- Panel 1: prediccion vs verdad
x = ax[0]; lim = (10, 70)
x.plot(lim, lim, "k--", lw=1, label="predicción perfecta")
for s in col:
    for i in range(12):
        if SP[i] != s: continue
        x.scatter(V[i], B[i], s=90 if AU[i] == "Detail" else 60, marker="o" if AT[i] == "Nital" else "s",
                  color=col[s], edgecolor="k", lw=0.6, zorder=3)
k = int(np.argmax(E)); x.annotate(f"peor caso: AsCast Detail Nital\nverdad {V[k]:.1f} %, B {B[k]:.1f} %\nerror {E[k]:.1f} pp",
                                  (V[k], B[k]), (33, 12.5), arrowprops=dict(arrowstyle="->"), fontsize=9)
x.axhspan(B.min(), B.max(), color="gray", alpha=0.12, label=f"rango de B: {B.min():.0f}–{B.max():.0f} %")
x.set_xlim(*lim); x.set_ylim(*lim); x.set_xlabel("fracción real de carburo (%)"); x.set_ylabel("predicción de B, BSE barata (%)")
x.set_title(f"B predice casi lo mismo en todas las regiones\n(correlación con la verdad: {r_corr:+.2f}, n = 12)", fontsize=11)
h = [plt.Line2D([], [], marker="o", ls="", color=col[s], markeredgecolor="k", label=s) for s in col]
h += [plt.Line2D([], [], marker="o", ls="", color="w", markeredgecolor="k", label="Nital (círculo)"),
      plt.Line2D([], [], marker="s", ls="", color="w", markeredgecolor="k", label="Vilella (cuadrado)")]
l1 = x.legend(handles=h, loc="upper left", fontsize=8); x.add_artist(l1); x.legend(loc="upper right", fontsize=8)
x.grid(alpha=0.25)
# --- Panel 2: error con signo por region, agrupado por especimen
x = ax[1]; orden = sorted(range(12), key=lambda i: (list(col).index(SP[i]), AU[i] != "Detail", AT[i] != "Nital"))
for j, i in enumerate(orden):
    x.bar(j, signed[i], color=col[SP[i]], edgecolor="k", lw=0.6)
    x.text(j, signed[i] + (1.2 if signed[i] >= 0 else -1.2), f"{signed[i]:+.1f}", ha="center", va="bottom" if signed[i] >= 0 else "top", fontsize=8)
x.axhline(0, color="k", lw=0.8)
x.set_xticks(range(12)); x.set_xticklabels([f"{AU[i][:3]}.\n{AT[i][:3]}." for i in orden], fontsize=8)
for s_i, s in enumerate(col):
    idx = [j for j, i in enumerate(orden) if SP[i] == s]
    x.text(np.mean(idx), x.get_ylim()[1] * 0.92 if False else 27, nombres[s], ha="center", color=col[s], fontweight="bold")
x.set_ylim(-42, 32); x.set_ylabel("error con signo: B − verdad (pp)")
x.set_title("B subestima las 4 regiones de AsCast y sobreestima las 4 de Q980_9h_AC\n(Det. = Detail, Ove. = Overview; Nit. = Nital, Vil. = Vilella)", fontsize=11)
x.grid(axis="y", alpha=0.25)
# --- Panel 3: la imagen del peor caso
if has_img:
    from pathlib import Path
    d = Path(a.processed); roi = "AsCast_Detail_Nital"
    im = np.load(d / "images" / f"{roi}__bse_low.npy"); lab = np.load(d / "labels" / f"{roi}.npy").astype(bool)
    x = ax[2]
    base = np.stack([im.astype(np.float32) / max(float(im.max()), 1)] * 3, -1)
    base[lab] = 0.5 * base[lab] + 0.5 * np.array([1, 0, 1]); x.imshow(base)
    x.set_title(f"{roi}\nBSE barata; magenta = carburo según la máscara\nverdad {100*lab.mean():.1f} %  ·  B {B[k]:.1f} %", fontsize=10)
    x.axis("off")
fig.suptitle("¿Qué falla? B (random forest de píxeles, BSE barata) en la evaluación externa", fontsize=13, y=1.0)
fig.text(0.5, -0.01, "Evaluación externa (entrena con 2 especímenes, prueba en el tercero; ejecutada una vez). Solo descriptiva: "
         "n efectivo = 3 especímenes, no se ajustó nada con esta figura. Cifras de tabla_regiones.csv (verdad y predicción redondeadas a 0,1).",
         ha="center", fontsize=8, wrap=True)
fig.tight_layout(); fig.savefig(a.salida, dpi=140, bbox_inches="tight"); print("listo:", a.salida, f"r={r_corr:.3f}")
