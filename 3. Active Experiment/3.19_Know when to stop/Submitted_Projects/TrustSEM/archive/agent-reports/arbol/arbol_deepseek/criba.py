"""Análisis libre: criba de señales de duda NO supervisadas (sin máscaras) contra el P5 exacto.

Reproduce la lógica de trabajo-3.19/senal.py sobre los errores YA VISTOS del banco interno
(base bse_low, verif_deepseek_dudar_s1). Los errores van fijos; la señal `risk` se calcula
solo de la imagen (o de metadatos). Prueba risk=rasgo y risk=-rasgo; imprime P2 y P5."""
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from pathlib import Path

IMG = Path("repos/michack3-reliable-sem/data/processed/images")

# Orden de las 24 filas del banco interno (6 grupos de 4, cada ROI aparece 2 veces)
rois24 = [
    "Q980_0h_WC_Detail_Nital", "Q980_0h_WC_Detail_Vilella", "Q980_0h_WC_Overview_Nital", "Q980_0h_WC_Overview_Vilella",
    "Q980_9h_AC_Detail_Nital", "Q980_9h_AC_Detail_Vilella", "Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella",
    "AsCast_Detail_Nital", "AsCast_Detail_Vilella", "AsCast_Overview_Nital", "AsCast_Overview_Vilella",
    "Q980_9h_AC_Detail_Nital", "Q980_9h_AC_Detail_Vilella", "Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella",
    "AsCast_Detail_Nital", "AsCast_Detail_Vilella", "AsCast_Overview_Nital", "AsCast_Overview_Vilella",
    "Q980_0h_WC_Detail_Nital", "Q980_0h_WC_Detail_Vilella", "Q980_0h_WC_Overview_Nital", "Q980_0h_WC_Overview_Vilella",
]
err24 = np.array([
    14.3694, 12.0450, 4.7101, 0.4202,
    1.8090, 10.9470, 7.4117, 5.7214,
    36.4193, 18.6693, 14.4724, 6.2468,
    20.7490, 28.0510, 27.4657, 24.9794,
    30.7823, 6.0763, 7.3414, 5.9818,
    5.1726, 6.0240, 25.1961, 17.1338,
])

rois12 = rois24[:12]  # cada ROI una vez
sp12 = {r: "_".join(r.split("_")[:2]) if r.startswith("Q980") else "AsCast" for r in rois12}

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

def features(a):
    a = a.astype(float)
    f = {}
    f["mean"] = a.mean(); f["std"] = a.std()
    an = norm(a)
    T = otsu(an)
    f["otsu_dark"] = float((an < T).mean())
    f["valley_w"] = float((np.abs(an - T) < 0.08).mean())
    suave = gaussian_filter(a, 1.0)
    f["noise"] = float(np.std(a - suave))
    g = np.hypot(sobel(a, axis=0), sobel(a, axis=1))
    f["grad_mean"] = float(g.mean())
    for q in (5, 95):
        f[f"p{q}"] = float(np.percentile(a, q))
    f["rango"] = float(np.percentile(a, 99) - np.percentile(a, 1))
    # bimodalidad: distancia entre modos (aproximada con histograma suavizado)
    s = gaussian_filter(a, 2.0)
    h, e = np.histogram(s, bins=64)
    c = 0.5 * (e[:-1] + e[1:])
    p = h / h.sum()
    # valle del histograma: minimo entre p10 y p90
    lo, hi = int(np.percentile(np.arange(64), 10)), int(np.percentile(np.arange(64), 90))
    f["valle_min"] = float(p[lo:hi].min())
    f["modo_sep"] = float(np.ptp([c[p[:40].argmax()], c[40 + p[40:].argmax()]]))
    return f

F = {}
for r in rois12:
    for v in ("bse_low",):
        a = np.load(IMG / f"{r}__{v}.npy")
        F[r] = features(a)

def riesgo24(nombre, valor12):
    """valor12: dict roi->float (12). Devuelve array de 24 riesgos en orden rois24."""
    return np.array([valor12[r] for r in rois24])

def p2p5(risk):
    risk = np.asarray(risk, dtype=float)
    if not np.isfinite(risk).all() or np.ptp(risk) == 0:
        return None, None
    grupos = [list(range(i, i + 4)) for i in range(0, 24, 4)]
    por = {}
    for i in range(0, 6, 2):
        a, b = grupos[i], grupos[i + 1]
        por.setdefault(rois24[b[0]][:len("Q980_0h_WC")], []).append(a)
        por.setdefault(rois24[a[0]][:len("Q980_0h_WC")], []).append(b)
    # clave por espécimen correcta
    por = {}
    for i in range(0, 6, 2):
        a, b = grupos[i], grupos[i + 1]
        sb = sp12[rois24[b[0]]]; sa = sp12[rois24[a[0]]]
        por.setdefault(sb, []).append(a)
        por.setdefault(sa, []).append(b)
    rng = np.random.default_rng(0)
    visto, azar, dentro = [], np.zeros(20000), np.zeros(20000)
    for dos in por.values():
        idx = np.concatenate(dos)
        e, r = err24[idx], risk[idx]
        visto.append(e[np.argsort(r, kind="stable")[:4]].mean())
        azar += e[np.argsort(rng.random((20000, 8)), axis=1)[:, :4]].mean(axis=1)
        mezcla = np.concatenate([rng.permuted(np.tile(risk[g], (20000, 1)), axis=1) for g in dos], axis=1)
        dentro += e[np.argsort(mezcla, axis=1, kind="stable")[:, :4]].mean(axis=1)
    n = len(por)
    azar, dentro, obs = azar / n, dentro / n, float(np.mean(visto))
    p2 = np.mean(azar <= obs + 1e-9)
    p5 = np.mean(dentro <= obs + 1e-9)
    return obs, p2, p5, np.mean(dentro)

# Señales: (nombre, dict roi->valor)
senal = {}
for k in F[rois12[0]].keys():
    senal[k] = {r: F[r][k] for r in rois12}
# metadato dwell: Nital=0.3us, Vilella=0.5us (dwell menor = más riesgo)
senal["dwell_neg"] = {r: (-3.0 if "Nital" in r else -5.0) for r in rois12}
senal["nital"] = {r: (1.0 if "Nital" in r else 0.0) for r in rois12}
# señal perfecta (sanity): riesgo = error real
senal["perfecta"] = {rois12[i]: err24[i] for i in range(12)}

print("=== criba de señales de duda (base bse_low, errores fijos) ===")
print(f"{'señal':12s} {'obs':>6s} {'P2':>6s} {'P5':>6s} {'nullP5':>7s}")
for name, v12 in senal.items():
    risk = riesgo24(name, v12)
    res = p2p5(risk)
    if res[0] is None:
        print(f"{name:12s}  (constante)")
        continue
    obs, p2, p5, nulo = res
    print(f"{name:12s} {obs:6.2f} {p2:6.3f} {p5:6.3f} {nulo:7.2f}")
