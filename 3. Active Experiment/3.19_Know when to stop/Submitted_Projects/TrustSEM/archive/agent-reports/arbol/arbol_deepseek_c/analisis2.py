"""Análisis libre 2 (sin máscaras): ¿alguna señal de imagen predice 'cuánto ayuda bse_high' (delta)?

Hipótesis física: la vista cara (más señal, menos ruido) ayuda donde la vista barata es RUIDOSA
o tiene bordes difusos. Pruebo rasgos de ruido/textura/borde contra delta (error_alto - error_bajo).
También compruebo si el brillo separa los tres especímenes (para poder decidir a qué espécimen pedirle).
"""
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
spec = [r.split("_")[0] for r in rois]
delta = np.array([
    0.41, 0.44, 2.74, 2.36,
    -0.83, -0.86, -2.71, -1.10,
    -1.35, -2.45, -3.22, -4.14,
])

def norm(a):
    low, high = np.percentile(a, [1, 99])
    return np.clip((a - low) / max(high - low, 1e-6), 0, 1)

def feats(a):
    a = a.astype(float)
    an = norm(a)
    suave = gaussian_filter(a, 1.0)
    f = {}
    f["mean"] = a.mean()
    f["std"] = a.std()
    f["noise1"] = float(np.std(a - suave))
    g = np.hypot(sobel(an, axis=0), sobel(an, axis=1))
    f["grad_mean"] = float(g.mean())
    f["grad_p90"] = float(np.percentile(g, 90))
    f["grad_p99"] = float(np.percentile(g, 99))
    # fracción de píxeles en la "zona de valle" del histograma (bordes dudosos)
    counts, edges = np.histogram(an, bins=64, range=(0, 1))
    c = (edges[1:] + edges[:-1]) / 2
    p = counts / counts.sum()
    w = np.cumsum(p); mu = np.cumsum(p * c)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    T = float(c[np.argmax(between)])
    f["otsu_T"] = T
    f["valley"] = float((np.abs(an - T) < 0.10).mean())
    return f

print("Correlación Spearman de cada rasgo (bse_low) con delta (cuánto ayuda la alta):")
print("(delta negativo = alta ayuda)")
F = []
for r in rois:
    a = np.load(IMG / f"{r}__bse_low.npy")
    F.append(feats(a))
keys = list(F[0].keys())
for k in keys:
    x = np.array([f[k] for f in F])
    rho = spearmanr(x, delta).statistic
    print(f"  {k:12s} rho={rho:+.3f}")

print("\nValores de rasgos clave por región:")
print(f"{'region':28s} {'delta':>6s} {'mean':>7s} {'std':>7s} {'noise1':>7s} {'grad_p90':>8s} {'valley':>7s}")
for i, r in enumerate(rois):
    f = F[i]
    print(f"{r:28s} {delta[i]:+6.2f} {f['mean']:7.1f} {f['std']:7.1f} {f['noise1']:7.1f} {f['grad_p90']:8.3f} {f['valley']:7.3f}")

print("\nSeparación de especímenes por brillo (mean de bse_low):")
for s in ("AsCast", "Q980_0h_WC", "Q980_9h_AC"):
    idx = [i for i, r in enumerate(rois) if spec[i] == s]
    m = [F[i]["mean"] for i in idx]
    print(f"  {s:12s} mean={np.mean(m):6.1f}  valores={[round(x) for x in m]}")
