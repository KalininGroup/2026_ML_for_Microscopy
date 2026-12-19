# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Is a candidate's `risk` any use for abstaining? Same tests P2 and P5 as in PROTOCOL-RISK.md, on internal rows.

P2: accepting the lower-risk half versus a random half.
P5: the same, but the random draw only shuffles the risk among regions of the same specimen (does it detect measurements or specimens?).
Standalone usage: python benchmark/stop_signal.py <carpeta_o_filas.csv>. The bench prints it only in --interno mode.
"""
import csv
import sys
from pathlib import Path

import numpy as np

SORTEOS = 20000


def movimiento(filas):
    """Does the prediction change with the image? Prediction/truth spread ratio and mean correlation within each group of 4."""
    disp, corr = [], []
    for i in range(0, len(filas), 4):
        p = np.array([float(f["fraction"]) for f in filas[i:i + 4]])
        v = np.array([float(f["verdad"]) for f in filas[i:i + 4]])
        disp.append(p.std() / v.std() if v.std() else 0.0)
        corr.append(float(np.corrcoef(p, v)[0, 1]) if p.std() and v.std() else 0.0)
    return (f"prediction vs truth per group: spread {np.mean(disp):.2f} (base 0.20), "
            f"mean correlation {np.mean(corr):+.2f} (base +0.25)")


def informe(filas):
    if len(filas) != 24:
        return f"risk: not evaluated (24 internal rows expected, got {len(filas)})"
    riesgo = np.array([float(f["risk"]) for f in filas])
    error = np.array([float(f["error_pp"]) for f in filas])
    if not np.isfinite(riesgo).all() or np.ptp(riesgo) == 0:
        return "risk: no signal (constant or missing)"
    # The bench yields groups of 4 (one test specimen); two consecutive groups share the excluded specimen.
    grupos = [list(range(i, i + 4)) for i in range(0, 24, 4)]
    por_entrenamiento = {}
    for i in range(0, 6, 2):
        a, b = grupos[i], grupos[i + 1]
        por_entrenamiento.setdefault(filas[b[0]]["specimen"], []).append(a)  # a was trained on b's specimen
        por_entrenamiento.setdefault(filas[a[0]]["specimen"], []).append(b)
    rng = np.random.default_rng(0)
    visto, azar, dentro = [], np.zeros(SORTEOS), np.zeros(SORTEOS)
    for dos in por_entrenamiento.values():
        idx = np.concatenate(dos)
        e, r = error[idx], riesgo[idx]
        visto.append(e[np.argsort(r, kind="stable")[:4]].mean())
        azar += e[np.argsort(rng.random((SORTEOS, 8)), axis=1)[:, :4]].mean(axis=1)
        mezcla = np.concatenate([rng.permuted(np.tile(riesgo[g], (SORTEOS, 1)), axis=1) for g in dos], axis=1)
        dentro += e[np.argsort(mezcla, axis=1, kind="stable")[:, :4]].mean(axis=1)
    n = len(por_entrenamiento)
    azar, dentro, obs = azar / n, dentro / n, float(np.mean(visto))
    p2, p5 = np.mean(azar <= obs + 1e-9), np.mean(dentro <= obs + 1e-9)
    from scipy.stats import spearmanr
    rho = [spearmanr(riesgo[g], error[g]).statistic if np.ptp(riesgo[g]) and np.ptp(error[g]) else 0.0 for g in grupos]
    return (f"risk-error Spearman per group: {' '.join(f'{x:+.2f}' for x in rho)}\n"
            f"risk, abstaining on the riskier 50 %: accepted {obs:.2f} pp (all {error.mean():.2f})\n"
            f"  P2 vs random {azar.mean():.2f} (p={p2:.3f}) | P5 shuffling within specimen {dentro.mean():.2f} (p={p5:.3f})")


if __name__ == "__main__":
    ruta = Path(sys.argv[1])
    ruta = ruta / "filas.csv" if ruta.is_dir() else ruta
    print(informe(list(csv.DictReader(ruta.open()))))
