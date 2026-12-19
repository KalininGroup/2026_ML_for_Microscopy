"""Criba 3: señal "distancia a la distribución de entrenamiento" (domain shift).

Para cada grupo de 4 regiones de prueba, el espécimen de entrenamiento es conocido
(estructura de pliegues). risk = distancia (Mahalanobis o L2 normalizada) de los descriptores
globales de la imagen de prueba al centroide del espécimen de entrenamiento. Sin máscaras."""
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from pathlib import Path

IMG = Path("repos/michack3-reliable-sem/data/processed/images")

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
# espécimen de entrenamiento de cada grupo
tr_por_grupo = ["Q980_9h_AC", "Q980_0h_WC", "Q980_9h_AC", "AsCast", "Q980_0h_WC", "AsCast"]

def sp(r):
    return "_".join(r.split("_")[:3]) if r.startswith("Q980") else "AsCast"

def norm(a):
    low, high = np.percentile(a, [1, 99])
    return np.clip((a - low) / max(high - low, 1e-6), 0, 1)

def desc(a):
    a = a.astype(float)
    an = norm(a)
    suave = gaussian_filter(a, 1.0)
    g = np.hypot(sobel(a, axis=0), sobel(a, axis=1))
    return np.array([
        np.percentile(a, 5), np.percentile(a, 25), np.percentile(a, 50),
        np.percentile(a, 75), np.percentile(a, 95),
        np.percentile(an, 25), np.percentile(an, 50), np.percentile(an, 75),
        a.std(), np.std(a - suave), g.mean(),
    ])

D = {r: desc(np.load(IMG / f"{r}__bse_low.npy")) for r in rois24[:12]}

def p2p5(risk):
    risk = np.asarray(risk, dtype=float)
    grupos = [list(range(i, i + 4)) for i in range(0, 24, 4)]
    por = {}
    for i in range(0, 6, 2):
        a, b = grupos[i], grupos[i + 1]
        por.setdefault(sp(rois24[b[0]]), []).append(a)
        por.setdefault(sp(rois24[a[0]]), []).append(b)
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
    return obs, np.mean(azar <= obs + 1e-9), np.mean(dentro <= obs + 1e-9), np.mean(dentro)

# centroide y cov por espécimen (sobre sus 4 ROIs)
centroides = {}
for s in ("AsCast", "Q980_0h_WC", "Q980_9h_AC"):
    xs = np.array([D[r] for r in rois24[:12] if sp(r) == s])
    centroides[s] = (xs.mean(0), xs.std(0))

def riesgo_distancias(norma="l2"):
    risk = np.zeros(24)
    for gi in range(6):
        tr = tr_por_grupo[gi]
        c, sd = centroides[tr]
        for j in range(4):
            r = rois24[gi * 4 + j]
            z = (D[r] - c) / (sd + 1e-6)
            if norma == "l2":
                risk[gi * 4 + j] = float(np.sqrt((z ** 2).mean()))
            else:
                risk[gi * 4 + j] = float(np.abs(z).mean())
    return risk

for norma in ("l2", "l1"):
    risk = riesgo_distancias(norma)
    obs, p2, p5, nulo = p2p5(risk)
    print(f"distancia {norma} a entrenamiento: obs={obs:.2f} P2={p2:.3f} P5={p5:.3f} null={nulo:.2f}")

# variante: distancia SOLO al espécimen de entrenamiento, pero usando solo brillo (p50, p95)
def riesgo_brillo():
    risk = np.zeros(24)
    for gi in range(6):
        tr = tr_por_grupo[gi]
        # centroide de brillo del espécimen de entrenamiento
        c = np.mean([D[r][2] for r in rois24[:12] if sp(r) == tr])  # p50
        for j in range(4):
            r = rois24[gi * 4 + j]
            risk[gi * 4 + j] = float(abs(D[r][2] - c))
    return risk
risk = riesgo_brillo()
obs, p2, p5, nulo = p2p5(risk)
print(f"distancia de brillo (p50) al entr.: obs={obs:.2f} P2={p2:.3f} P5={p5:.3f} null={nulo:.2f}")

# para comparar: risk = |verdad_ROI - media_entrenamiento| usando la verdad (oráculo con nivel conocido)
verdad12 = {r: v for r, v in zip(rois24[:12], [
    0.4169, 0.4000, 0.2183, 0.2655, 0.2784, 0.1932, 0.2086, 0.2163, 0.6205, 0.4581, 0.4112, 0.3254])}
media_tr = {"AsCast": 0.4538, "Q980_0h_WC": 0.3251, "Q980_9h_AC": 0.2241}
risk = np.array([abs(verdad12[rois24[i]] - media_tr[tr_por_grupo[i // 4]]) for i in range(24)])
obs, p2, p5, nulo = p2p5(risk)
print(f"oráculo |verdad - media_entr|:      obs={obs:.2f} P2={p2:.4f} P5={p5:.4f} null={nulo:.2f}")
