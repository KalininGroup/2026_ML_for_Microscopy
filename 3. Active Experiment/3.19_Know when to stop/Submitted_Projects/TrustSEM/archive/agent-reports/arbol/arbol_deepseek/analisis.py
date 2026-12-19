"""Análisis libre (sin máscaras): qué rasgos de la imagen siguen a la fracción de carburo
DENTRO de cada muestra. La verdad por ROI viene de corridas internas ya vistas (fija)."""
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from scipy.stats import spearmanr
from pathlib import Path

IMG = Path("repos/michack3-reliable-sem/data/processed/images")

rois = [
    "AsCast_Detail_Nital", "AsCast_Detail_Vilella", "AsCast_Overview_Nital", "AsCast_Overview_Vilella",
    "Q980_0h_WC_Detail_Nital", "Q980_0h_WC_Detail_Vilella", "Q980_0h_WC_Overview_Nital", "Q980_0h_WC_Overview_Vilella",
    "Q980_9h_AC_Detail_Nital", "Q980_9h_AC_Detail_Vilella", "Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella",
]
truth = {
    "AsCast_Detail_Nital": 0.6205, "AsCast_Detail_Vilella": 0.4581,
    "AsCast_Overview_Nital": 0.4112, "AsCast_Overview_Vilella": 0.3254,
    "Q980_0h_WC_Detail_Nital": 0.4169, "Q980_0h_WC_Detail_Vilella": 0.4000,
    "Q980_0h_WC_Overview_Nital": 0.2183, "Q980_0h_WC_Overview_Vilella": 0.2655,
    "Q980_9h_AC_Detail_Nital": 0.2784, "Q980_9h_AC_Detail_Vilella": 0.1932,
    "Q980_9h_AC_Overview_Nital": 0.2086, "Q980_9h_AC_Overview_Vilella": 0.2163,
}
sp = {r: r.split("_")[0] for r in rois}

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
    f = {}
    a = a.astype(float)
    f["mean"] = a.mean(); f["median"] = np.median(a); f["std"] = a.std()
    for q in (1, 5, 10, 25, 50, 75, 90, 95, 99):
        f[f"p{q}"] = np.percentile(a, q)
    an = norm(a)
    T = otsu(an)
    f["otsu_T"] = T
    f["otsu_dark"] = float((an < T).mean())          # fracción del modo oscuro (carburos)
    f["otsu_minor"] = min(f["otsu_dark"], 1 - f["otsu_dark"])
    f["valley_w"] = float((np.abs(an - T) < 0.08).mean())   # ancho de la zona de valle
    # fracción oscura a distintos umbrales FIJOS sobre la imagen normalizada
    for t in (0.2, 0.3, 0.4, 0.5):
        f[f"dark<{t}"] = float((an < t).mean())
    suave = gaussian_filter(a, 1.0)
    f["noise"] = float(np.std(a - suave))
    g = np.hypot(sobel(a, axis=0), sobel(a, axis=1))
    f["grad_mean"] = float(g.mean())
    f["grad_p90"] = float(np.percentile(g, 90))
    # longitud de correlación (autocorrelación a lo largo de x, submuestreada)
    row = a[512, ::4].astype(float); row -= row.mean()
    ac = np.correlate(row, row, "full")[len(row) - 1:]; ac /= ac[0]
    f["corr_len"] = float(np.argmax(ac < 1 / np.e)) if (ac < 1 / np.e).any() else float(len(row))
    return f

names = None
rows = {}
for v in ("bse_low", "bse_high"):
    F = []
    for r in rois:
        a = np.load(IMG / f"{r}__{v}.npy")
        d = feats(a)
        if names is None:
            names = list(d.keys())
        F.append([d[k] for k in names])
    F = np.array(F)
    print(f"\n=== {v}: correlación Spearman de cada rasgo con la verdad ===")
    print(f"{'rasgo':12s} {'global':>7s} {'AsCast':>7s} {'Q0h':>7s} {'Q9h':>7s}")
    for j, k in enumerate(names):
        g = spearmanr(F[:, j], [truth[r] for r in rois]).statistic
        rhos = []
        for s in ("AsCast", "Q980_0h_WC", "Q980_9h_AC"):
            idx = [i for i, r in enumerate(rois) if sp[r] == s]
            rhos.append(spearmanr(F[idx, j], [truth[rois[i]] for i in idx]).statistic)
        print(f"{k:12s} {g:+7.2f} {rhos[0]:+7.2f} {rhos[1]:+7.2f} {rhos[2]:+7.2f}")
    # imprimir los valores de unos rasgos clave por región
    print(f"\n--- {v}: valores por región (verdad, otsu_dark, dark<0.3, dark<0.4, mean, noise, grad_mean) ---")
    for i, r in enumerate(rois):
        print(f"{r:28s} v={truth[r]:.3f} od={F[i,names.index('otsu_dark')]:.3f} "
              f"d3={F[i,names.index('dark<0.3')]:.3f} d4={F[i,names.index('dark<0.4')]:.3f} "
              f"mean={F[i,names.index('mean')]:6.1f} noise={F[i,names.index('noise')]:5.1f} "
              f"grad={F[i,names.index('grad_mean')]:5.1f}")
