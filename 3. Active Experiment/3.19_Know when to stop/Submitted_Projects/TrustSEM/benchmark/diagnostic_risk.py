# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Tests P1-P4 of PROTOCOL-RISK.md, using only the internal bench rows already generated (trains nothing)."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

RES = Path(__file__).parent / "results"


def leer(carpeta):
    filas = list(csv.DictReader(open(RES / carpeta / "filas.csv")))
    grupos = [filas[i:i + 4] for i in range(0, len(filas), 4)]
    # For each excluded specimen, the bench goes through the two remaining ones: it validates on one and trains on the other.
    todas = {f["specimen"] for f in filas}
    salida = []
    for i in range(0, len(grupos), 2):
        a, b = grupos[i][0]["specimen"], grupos[i + 1][0]["specimen"]
        assert a != b and {a, b} < todas
        salida += [(b, a, grupos[i]), (a, b, grupos[i + 1])]  # (trains on, tests on, rows)
    return salida


def col(filas, k):
    return np.array([float(f[k]) for f in filas])


# Optional: python diagnostic_risk.py <carpeta_baja> <carpeta_alta> (to repeat with other seeds)
cb, ca = sys.argv[1:3] if len(sys.argv) > 2 else ("claude_code_r2_R2-1", "claude_code_r2_alta")
baja, alta = leer(cb), leer(ca)

for nombre, grupos in [("B bse_low", baja), ("B bse_high", alta)]:
    print(f"\n== {nombre}: error medio {np.mean([col(g, 'error_pp').mean() for _, _, g in grupos]):.2f} pp")
    rho = [spearmanr(col(g, "risk"), col(g, "error_pp")).statistic for _, _, g in grupos]
    for (tr, te, g), r in zip(grupos, rho):
        print(f"  entrena {tr:11s} prueba {te:11s} rho={r:+.2f} riesgo={col(g, 'risk').mean():.3f} error={col(g, 'error_pp').mean():5.1f}")
    print(f"P1: media {np.mean(rho):+.2f}, positivos {sum(r > 0 for r in rho)}/6")

    rng = np.random.default_rng(0)
    entrenamientos = sorted({tr for tr, _, _ in grupos})
    pruebas = {tr: [f for t, _, g in grupos if t == tr for f in g] for tr in entrenamientos}
    for cob in (0.5, 0.75):
        k = int(8 * cob)
        obs, azar = [], np.zeros(20000)
        for tr in entrenamientos:
            f = pruebas[tr]
            err, riesgo = col(f, "error_pp"), col(f, "risk")
            obs.append(err[np.argsort(riesgo, kind="stable")[:k]].mean())
            azar += err[np.argsort(rng.random((20000, 8)), axis=1)[:, :k]].mean(axis=1)
        azar /= len(entrenamientos)
        print(f"P2 cobertura {cob:.0%}: aceptadas {np.mean(obs):.2f} vs azar {azar.mean():.2f} (p={np.mean(azar <= np.mean(obs)):.3f})"
              f" por entrenamiento: {', '.join(f'{x:.1f}' for x in obs)}")

    # P5: at random ONLY within each test specimen (keeps how many regions are accepted from each specimen, on average).
    obs, nulo = [], np.zeros(20000)
    for tr in entrenamientos:
        dos = [g for t, _, g in grupos if t == tr]
        err = np.concatenate([col(g, "error_pp") for g in dos])
        riesgo = [col(g, "risk") for g in dos]
        obs.append(err[np.argsort(np.concatenate(riesgo), kind="stable")[:4]].mean())
        mezclado = np.concatenate([rng.permuted(np.tile(r, (20000, 1)), axis=1) for r in riesgo], axis=1)
        nulo += err[np.argsort(mezclado, axis=1, kind="stable")[:, :4]].mean(axis=1)
    nulo /= len(entrenamientos)
    print(f"P5 dentro de la muestra, 50%: aceptadas {np.mean(obs):.2f} vs permutado {nulo.mean():.2f} (p={np.mean(nulo <= np.mean(obs) + 1e-9):.3f})")

    for tr in entrenamientos:
        dos = [g for t, _, g in grupos if t == tr]
        i = int(np.argmax([col(g, "risk").mean() for g in dos]))
        j = int(np.argmax([col(g, "error_pp").mean() for g in dos]))
        print(f"P3 entrena {tr:11s}: más riesgo = más error: {'sí' if i == j else 'no'}")

gan = []
for (tr, te, g), (tr2, te2, h) in zip(baja, alta):
    assert (tr, te) == (tr2, te2) and [f["roi"] for f in g] == [f["roi"] for f in h]
    gan.append(spearmanr(col(g, "risk"), col(g, "error_pp") - col(h, "error_pp")).statistic)
print(f"\nP4 (riesgo vs ganancia al pedir la cara): {', '.join(f'{r:+.2f}' for r in gan)}; media {np.mean(gan):+.2f}, positivos {sum(r > 0 for r in gan)}/6")
