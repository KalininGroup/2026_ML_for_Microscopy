# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""EXPLORATORY: looks for patterns with 256 px tiles (12 regions x 16 = 192 points).
Uses the masks to look, not to validate anything. Tiles from the same image are NOT independent."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

RAIZ = Path(__file__).resolve().parent.parent
D = RAIZ / "repos/michack3-reliable-sem/data/processed"
OUT = RAIZ / "benchmark/results/patrones"
OUT.mkdir(parents=True, exist_ok=True)
ESPEC = {"AsCast": "#2a78d6", "Q980_0h_WC": "#1baf7a", "Q980_9h_AC": "#eda100"}
FORMA = {"Nital": "o", "Vilella": "^"}


def otsu(v):
    h, e = np.histogram(v, bins=256)
    c = (e[:-1] + e[1:]) / 2
    w = np.cumsum(h) / h.sum()
    mu = np.cumsum(h * c) / h.sum()
    s = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return c[np.argmax(s)]


trozos, regiones = [], []
for reg in json.loads((D / "index.json").read_text())["regions"]:
    roi, esp = reg["roi"], reg["specimen"]
    a = np.load(D / "images" / f"{roi}__bse_low.npy").astype(float)
    m = np.load(D / "labels" / f"{roi}.npy") > 0
    lo, hi = np.percentile(a, [1, 99])
    n = np.clip((a - lo) / (hi - lo), 0, 1)
    suave = gaussian_filter(n, 1)
    osc = suave < otsu(suave)
    grad = np.hypot(*np.gradient(suave))
    ruido = np.abs(n - suave)
    regiones.append(roi)
    for i in range(0, 1024, 256):
        for j in range(0, 1024, 256):
            s = np.s_[i:i + 256, j:j + 256]
            trozos.append({"roi": roi, "esp": esp, "ataque": roi.rsplit("_", 1)[1], "verdad": 100 * m[s].mean(),
                           "brillo": a[s].mean(), "brillo_norm": n[s].mean(), "oscuro": 100 * osc[s].mean(),
                           "textura": grad[s].mean(), "ruido": np.median(ruido[s]), "contraste": n[s].std()})

val = lambda k, g: np.array([t[k] for t in g])
MEDIDAS = [("oscuro", "pixeles oscuros (umbral Otsu, %)"), ("brillo_norm", "gris medio (normalizado)"),
           ("brillo", "gris medio (imagen cruda)"), ("textura", "textura (gradiente medio)"),
           ("contraste", "contraste (desviacion)"), ("ruido", "ruido (residuo)")]


def puntos(ax, x, y):
    for esp, color in ESPEC.items():
        for ataque, forma in FORMA.items():
            g = [t for t in trozos if t["esp"] == esp and t["ataque"] == ataque]
            ax.scatter(val(x, g), val(y, g), s=20, c=color, marker=forma, alpha=0.8, edgecolors="white",
                       linewidths=0.5, label=f"{esp} · {ataque}")
    ax.grid(color="0.92", lw=0.6); ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)


def corr_dentro(k):
    return np.mean([np.corrcoef(val(k, g), val("verdad", g))[0, 1]
                    for g in ([t for t in trozos if t["roi"] == r] for r in regiones)])


fig, ejes = plt.subplots(2, 3, figsize=(13, 8.6), sharey=True)
print("medida | correlacion con la verdad: todos juntos | dentro de cada imagen")
for ax, (k, nombre) in zip(ejes.flat, MEDIDAS):
    puntos(ax, k, "verdad")
    r_todos = np.corrcoef(val(k, trozos), val("verdad", trozos))[0, 1]
    print(f"{k} | {r_todos:+.2f} | {corr_dentro(k):+.2f}")
    ax.set_title(f"r todos = {r_todos:+.2f} · r dentro de cada imagen = {corr_dentro(k):+.2f}", fontsize=9)
    ax.set_xlabel(nombre)
for ax in ejes[:, 0]:
    ax.set_ylabel("carburo real (%)")
h, l = ejes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
fig.suptitle("Cada punto es un trozo de 256 px: ¿qué medida de la imagen sigue al carburo real?")
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
fig.savefig(OUT / "medidas_vs_carburo.png", dpi=130); plt.close(fig)

fig, ejes = plt.subplots(3, 4, figsize=(13, 9.6), sharex=True, sharey=True)
rectas = []
for ax, r in zip(ejes.flat, regiones):
    g = [t for t in trozos if t["roi"] == r]
    x, y = val("oscuro", g), val("verdad", g)
    b, a0 = np.polyfit(x, y, 1)
    rc = np.corrcoef(x, y)[0, 1]
    rectas.append((r, a0, b, rc, float(np.mean(y - x))))
    ax.plot([0, 100], [0, 100], color="0.6", lw=1, ls="--")
    ax.plot([x.min(), x.max()], [a0 + b * x.min(), a0 + b * x.max()], color="0.25", lw=1.4)
    ax.scatter(x, y, s=22, c=ESPEC[g[0]["esp"]], marker=FORMA[g[0]["ataque"]], edgecolors="white", linewidths=0.5)
    ax.set_title(f"{r}\nr = {rc:+.2f} · pendiente {b:.2f} · desfase {np.mean(y - x):+.0f} pp", fontsize=8.5)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(color="0.92", lw=0.6); ax.set_axisbelow(True)
for ax in ejes[-1]:
    ax.set_xlabel("pixeles oscuros (%)")
for ax in ejes[:, 0]:
    ax.set_ylabel("carburo real (%)")
fig.suptitle("Imagen por imagen: 16 trozos cada una (linea punteada = contar oscuros acertaria; linea negra = ajuste)")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(OUT / "por_imagen.png", dpi=130); plt.close(fig)

print("\nimagen | r | pendiente | desfase (real - oscuros)")
for r, a0, b, rc, des in rectas:
    print(f"{r} | {rc:+.2f} | {b:.2f} | {des:+.1f}")
e_crudo = np.mean(np.abs(val("oscuro", trozos) - val("verdad", trozos)))
e_des = np.mean([abs(t["oscuro"] + next(x[4] for x in rectas if x[0] == t["roi"]) - t["verdad"]) for t in trozos])
print(f"\nerror por trozo contando oscuros: {e_crudo:.1f} pp; si se conociera el desfase de cada imagen: {e_des:.1f} pp")

# Summary plot (recommended by Fable and MiMo): the pattern and the offset per image
RARAS = {"AsCast_Detail_Nital": "black etch grooves at the borders", "Q980_0h_WC_Overview_Nital": "dark mottled matrix"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
for esp, color in ESPEC.items():
    for ataque, forma in FORMA.items():
        for rara in (False, True):
            g = [t for t in trozos if t["esp"] == esp and t["ataque"] == ataque and (t["roi"] in RARAS) == rara]
            if g:
                a1.scatter(val("oscuro", g), val("verdad", g), s=26, marker=forma, linewidths=1,
                           facecolors="none" if rara else color, edgecolors=color if rara else "white",
                           label=None if rara else f"{esp} · {ataque}")
a1.plot([0, 100], [0, 100], color="0.55", lw=1, ls="--")
a1.text(12, 101, "hollow = " + RARAS["AsCast_Detail_Nital"], fontsize=8.5)
a1.text(61, 9, "hollow = " + RARAS["Q980_0h_WC_Overview_Nital"], fontsize=8.5)
a1.set_xlabel("dark pixels in the tile (%)"); a1.set_ylabel("true carbide (%)")
a1.set_title("Darker = more carbide (192 tiles)", fontsize=10); a1.set_ylim(-4, 108)
a1.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.62, 0.93))
for k, (r, _, _, _, des) in enumerate(sorted(rectas, key=lambda x: x[4])):
    esp = next(e for e in ESPEC if r.startswith(e))
    a2.scatter(des, k, s=60, c="none" if r in RARAS else ESPEC[esp], edgecolors=ESPEC[esp],
               marker=FORMA[r.rsplit("_", 1)[1]], linewidths=1.5)
    a2.text(-59, k, r.replace("_", " "), fontsize=8, va="center")
a2.axvline(0, color="0.55", lw=1, ls="--"); a2.set_yticks([]); a2.set_xlim(-60, 55)
a2.set_xlabel("offset: true carbide - dark pixels (pp)")
a2.set_title("But every image starts from a different offset (12 images)", fontsize=10)
for ax in (a1, a2):
    ax.grid(color="0.92", lw=0.6); ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
fig.suptitle("EXPLORATORY (reference masks were used to look): the problem is where to start counting", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "resumen_patron.png", dpi=140); plt.close(fig)
