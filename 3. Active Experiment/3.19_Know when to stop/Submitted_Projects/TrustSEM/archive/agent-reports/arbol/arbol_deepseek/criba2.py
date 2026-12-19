"""Criba 2: techos y señales clave. Errores de la base (bse_low) fijos.

- perfecta24: riesgo = error real de CADA fila (oráculo que lo sabe todo).
- oracle_img: riesgo = error medio de cada ROI (lo mejor alcanzable por una señal
  determinista de la imagen, que da un único valor por ROI en sus dos grupos).
- p95 / mean / dwell: ya cribadas, repetidas para comparar signo y estabilidad.
"""
import numpy as np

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

def sp(r):
    return "_".join(r.split("_")[:2]) if r.startswith("Q980") else "AsCast"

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

# perfecta24: error real de cada fila
obs, p2, p5, nulo = p2p5(err24)
print(f"perfecta24 (error real por fila):  obs={obs:.2f} P2={p2:.4f} P5={p5:.4f} null={nulo:.2f}")

# oracle_img: error medio por ROI (12 valores)
med = {}
for r, e in zip(rois24, err24):
    med.setdefault(r, []).append(e)
oracle = {r: float(np.mean(v)) for r, v in med.items()}
risk = np.array([oracle[r] for r in rois24])
obs, p2, p5, nulo = p2p5(risk)
print(f"oracle_img (error medio por ROI):   obs={obs:.2f} P2={p2:.4f} P5={p5:.4f} null={nulo:.2f}")

# error medio por ROI, tabla
print("\nerror medio por ROI:")
for r in sorted(oracle, key=lambda x: (sp(x), -oracle[x])):
    print(f"  {sp(r):11s} {r:26s} {oracle[r]:5.2f}")
