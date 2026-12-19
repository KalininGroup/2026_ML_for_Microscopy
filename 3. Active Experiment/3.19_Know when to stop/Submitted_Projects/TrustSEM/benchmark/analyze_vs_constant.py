#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Measures each candidate AGAINST the constant predictor of its own fold (query 01 to Fable, hypothesis H1).

Idea: in the internal bench each fold trains on one specimen; the `PLANTILLA` control predicts the mean of
that specimen (a constant). If a candidate barely departs from that constant, it adds no image signal.
All internal `filas.csv` files have the same 24 rows in the same order, so they are aligned by position.
Usage: .venvs/sem319/bin/python benchmark/analyze_vs_constant.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
EXTREMA = "AsCast_Detail_Nital"  # extreme region flagged in the diagnostics (reported with and without it)


def leer(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))


def spearman(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def main():
    const = leer(RAIZ / "benchmark/results/PLANTILLA_interno/filas.csv")
    cands = {}
    for p in sorted(RAIZ.glob("benchmark/results/*_interno/filas.csv")) + sorted(RAIZ.glob("benchmark/results/*_R2-*/filas.csv")) + sorted(RAIZ.glob("benchmark/results/claude_code_r2_[as]*/filas.csv")):
        n = p.parent.name.replace("_interno", "")
        if n in {"PLANTILLA", "ejemplo_otsu"}:
            continue
        r = leer(p)
        if len(r) == len(const):
            cands[n] = r
    y = np.array([float(r["verdad"]) for r in const]) * 100
    c = np.array([float(r["fraction"]) for r in const]) * 100
    esp = np.array([r["specimen"] for r in const]); roi = np.array([r["roi"] for r in const])
    sin = roi != EXTREMA
    print(f"filas alineadas: {len(const)} | constante por pliegue (media del espécimen de entrenamiento)")
    print(f"MAE de la constante: {np.mean(np.abs(c - y)):.2f} pp (sin la región extrema: {np.mean(np.abs(c - y)[sin]):.2f})\n")
    print(f"{'candidato':26s} {'MAE':>6s} {'sin ext.':>8s} {'|cand-const|':>12s} {'gana a const.':>13s} {'rho intra-esp.':>14s}")
    for n, r in cands.items():
        f = np.array([float(x["fraction"]) for x in r]) * 100
        err, errc = np.abs(f - y), np.abs(c - y)
        gana = int(np.sum(err < errc)); apart = np.mean(np.abs(f - c))
        rhos = []
        for e in sorted(set(esp)):
            for k in (0, 1):  # two folds per specimen: even/odd rows of the block
                idx = np.flatnonzero(esp == e)
                idx = idx[:4] if k == 0 else idx[4:8]
                rhos.append(spearman(f[idx], y[idx]))
        print(f"{n:26s} {err.mean():6.2f} {err[sin].mean():8.2f} {apart:12.2f} {gana:>8d}/{len(r):<4d} {np.nanmean(rhos):14.2f}")
    print("\nLectura: |cand-const| pequeño = casi constante; 'gana a const.' ≈ mitad = sin ventaja clara;")
    print("rho intra-esp. ≈ 0 = no ordena las regiones de un espécimen por su fracción real.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
