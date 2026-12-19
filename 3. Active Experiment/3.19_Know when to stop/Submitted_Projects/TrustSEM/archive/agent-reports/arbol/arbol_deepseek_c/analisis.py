"""Análisis libre (sin máscaras): ¿qué señal de la vista barata separa 'bse_high ayuda' de 'bse_high estorba'?

Dato ya medido (banco interno, base A2): bse_high ayuda a Q980 (0h y 9h) y ESTORBA a AsCast.
Aquí busco una señal calculable SIN máscara (brillo, modo oscuro, textura) que identifique el espécimen
AsCast frente a Q980, para decidir dónde pedir la vista cara.
"""
import numpy as np
from pathlib import Path

IMG = Path("repos/michack3-reliable-sem/data/processed/images")

rois = [
    "AsCast_Detail_Nital", "AsCast_Detail_Vilella", "AsCast_Overview_Nital", "AsCast_Overview_Vilella",
    "Q980_0h_WC_Detail_Nital", "Q980_0h_WC_Detail_Vilella", "Q980_0h_WC_Overview_Nital", "Q980_0h_WC_Overview_Vilella",
    "Q980_9h_AC_Detail_Nital", "Q980_9h_AC_Detail_Vilella", "Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella",
]
specimen = [r.split("_")[0] for r in rois]
# delta = error_pp(bse_high) - error_pp(bse_low) por región (media de 2 configuraciones de entrenamiento); <0 = high ayuda
delta = {
    "AsCast_Detail_Nital": 0.41, "AsCast_Detail_Vilella": 0.44,
    "AsCast_Overview_Nital": 2.74, "AsCast_Overview_Vilella": 2.36,
    "Q980_0h_WC_Detail_Nital": -0.83, "Q980_0h_WC_Detail_Vilella": -0.86,
    "Q980_0h_WC_Overview_Nital": -2.71, "Q980_0h_WC_Overview_Vilella": -1.10,
    "Q980_9h_AC_Detail_Nital": -1.35, "Q980_9h_AC_Detail_Vilella": -2.45,
    "Q980_9h_AC_Overview_Nital": -3.22, "Q980_9h_AC_Overview_Vilella": -4.14,
}
truth = {
    "AsCast_Detail_Nital": 0.6205, "AsCast_Detail_Vilella": 0.4581,
    "AsCast_Overview_Nital": 0.4112, "AsCast_Overview_Vilella": 0.3254,
    "Q980_0h_WC_Detail_Nital": 0.4169, "Q980_0h_WC_Detail_Vilella": 0.4000,
    "Q980_0h_WC_Overview_Nital": 0.2183, "Q980_0h_WC_Overview_Vilella": 0.2655,
    "Q980_9h_AC_Detail_Nital": 0.2784, "Q980_9h_AC_Detail_Vilella": 0.1932,
    "Q980_9h_AC_Overview_Nital": 0.2086, "Q980_9h_AC_Overview_Vilella": 0.2163,
}


def otsu(a):
    counts, edges = np.histogram(a, bins=128, range=(0, 1))
    c = (edges[1:] + edges[:-1]) / 2
    p = counts / counts.sum()
    w = np.cumsum(p); mu = np.cumsum(p * c)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(c[np.argmax(between)])


def norm(a):
    low, high = np.percentile(a, [1, 99])
    return np.clip((a - low) / max(high - low, 1e-6), 0, 1)


def feats(a):
    a = a.astype(float)
    an = norm(a)
    T = otsu(an)
    f = {}
    f["mean"] = a.mean()
    f["median"] = np.median(a)
    f["p10"] = np.percentile(a, 10)
    f["p25"] = np.percentile(a, 25)
    f["p75"] = np.percentile(a, 75)
    f["p90"] = np.percentile(a, 90)
    f["otsu_dark"] = float((an < T).mean())
    f["dark<0.3"] = float((an < 0.3).mean())
    f["dark<0.4"] = float((an < 0.4).mean())
    f["dark<0.5"] = float((an < 0.5).mean())
    f["std"] = a.std()
    return f


print(f"{'region':28s} {'spec':6s} {'truth':>6s} {'delta':>6s} {'mean':>7s} {'median':>7s} {'p10':>6s} {'p90':>6s} {'otsu_dark':>9s} {'dark<0.3':>8s} {'dark<0.4':>8s}")
for v in ("bse_low", "bse_high", "se_low"):
    print(f"\n===== vista {v} =====")
    for r in rois:
        a = np.load(IMG / f"{r}__{v}.npy")
        f = feats(a)
        print(f"{r:28s} {specimen[rois.index(r)]:6s} {truth[r]:6.3f} {delta[r]:+6.2f} "
              f"{f['mean']:7.1f} {f['median']:7.1f} {f['p10']:6.1f} {f['p90']:6.1f} "
              f"{f['otsu_dark']:9.3f} {f['dark<0.3']:8.3f} {f['dark<0.4']:8.3f}")
