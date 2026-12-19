#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Cross-candidate diagnostics from their `filas.csv` files (INTERNAL results already computed).

Usage: .venvs/sem319/bin/python benchmark/analyze_rows.py
Prints: (1) error per region and candidate, (2) signed bias (over/underestimation), (3) relationship between
risk and error, (4) whether requesting the high view helped. Read-only; it trains nothing.
Methodological WARNING: these figures cover the 12 regions; use them to form hypotheses and test those with
new experiments, NOT to tune thresholds on them.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]


def cargar():
    out = {}
    for p in sorted(RAIZ.glob("benchmark/results/*_interno/filas.csv")) + sorted(RAIZ.glob("borradores/*/filas.csv")):
        nombre = p.parent.name.replace("_interno", "")
        if nombre in {"PLANTILLA", "ejemplo_otsu"}:
            continue
        with p.open() as f:
            out[f"{nombre}"] = list(csv.DictReader(f))
    return out


def spearman(a, b):
    if len(a) < 4 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    datos = cargar()
    print("candidatos:", ", ".join(datos))
    # 1) error per region (mean over the internal folds where it appears)
    regiones = sorted({r["roi"] for d in datos.values() for r in d})
    print("\n== 1) ERROR por región (pp, media entre pliegues internos) ==")
    print(f"{'región':26s} " + " ".join(f"{n[:9]:>9s}" for n in datos) + "   verdad")
    verdad = {}
    for roi in regiones:
        fila = []
        for n, d in datos.items():
            e = [float(r["error_pp"]) for r in d if r["roi"] == roi]
            fila.append(np.mean(e) if e else float("nan"))
            for r in d:
                if r["roi"] == roi:
                    verdad[roi] = float(r["verdad"])
        print(f"{roi:26s} " + " ".join(f"{x:9.1f}" for x in fila) + f"   {100 * verdad.get(roi, float('nan')):5.1f}%")
    # 2) signed bias
    print("\n== 2) SESGO con signo (predicción − verdad, pp): >0 sobreestima, <0 subestima ==")
    for n, d in datos.items():
        s = defaultdict(list)
        for r in d:
            s[r["specimen"]].append((float(r["fraction"]) - float(r["verdad"])) * 100)
        print(f"{n[:22]:22s} " + " | ".join(f"{k[:10]}: {np.mean(v):+6.1f}" for k, v in sorted(s.items())))
    # 3) does the risk rank the error?
    print("\n== 3) ¿El riesgo predice el error? (Spearman riesgo vs error; ~0 o negativo = no sirve) ==")
    for n, d in datos.items():
        rk = np.array([float(r["risk"]) for r in d]); er = np.array([float(r["error_pp"]) for r in d])
        ok = np.isfinite(rk)
        print(f"{n[:22]:22s} rho={spearman(rk[ok], er[ok]):+.2f}  (n={int(ok.sum())})")
    # 4) high view
    print("\n== 4) ¿Pedir bse_high ayudó? ATENCIÓN: los 'sin alta' (n=2) son la región extrema; esta comparación mide regiones, NO vistas (corregido tras la consulta 01) ==")
    for n, d in datos.items():
        con = [float(r["error_pp"]) for r in d if "bse_high" in r["vistas"]]
        sin = [float(r["error_pp"]) for r in d if "bse_high" not in r["vistas"]]
        if con and sin:
            print(f"{n[:22]:22s} con alta: {np.mean(con):5.1f} pp (n={len(con)}) | sin alta: {np.mean(sin):5.1f} pp (n={len(sin)})")
        elif con:
            print(f"{n[:22]:22s} siempre pide alta (n={len(con)}): {np.mean(con):5.1f} pp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
