#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Compares ALL candidates on the same INTERNAL bench and writes a table.

Usage: .venvs/sem319/bin/python benchmark/compare.py
Looks for borradores/*/candidato_*.py and benchmark/candidates/claude_code.py. It never runs the held-out evaluation mode.
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

RAIZ = harness.RAIZ


def main():
    rutas = sorted(RAIZ.glob("borradores/*/candidato_*.py")) + [RAIZ / "benchmark/candidates/claude_code.py"]
    ds = harness.Dataset(RAIZ / "repos/michack3-reliable-sem/data/processed")
    filas_tabla, ctrl_ref = [], None
    for ruta in rutas:
        nombre = ruta.parent.name if ruta.parent.name != "candidates" else "claude_code"
        try:
            filas, ctrl = harness.evaluar(harness.cargar_candidato(ruta), ds, interno=True)
            r = harness.resumir(filas)
            ctrl_ref = ctrl_ref or ctrl
            filas_tabla.append((nombre, r))
        except Exception as e:  # a broken candidate must not bring down the comparison
            filas_tabla.append((nombre, {"error": f"{type(e).__name__}: {e}"}))
            traceback.print_exc(limit=2)
    fmt = lambda x, n=2: "—" if x is None else f"{x:.{n}f}"
    lineas = ["| candidato | MAE(todas) pp | cobertura | MAE(aceptadas) pp | paradas erróneas/todas | coste medio |",
              "| --- | --- | --- | --- | --- | --- |"]
    for nombre, r in sorted(filas_tabla, key=lambda t: t[1].get("mae_todas_pp", 1e9)):
        if "error" in r:
            lineas.append(f"| {nombre} | ERROR: {r['error']} | | | | |")
        else:
            lineas.append(f"| {nombre} | {fmt(r['mae_todas_pp'])} | {fmt(r['cobertura'])} | {fmt(r['mae_aceptadas_pp'])} | "
                          f"{fmt(r['paradas_erroneas_de_todas'])} | {r['coste_medio']:.0f} |")
    if ctrl_ref:
        lineas += ["", "Controles (MAE pp, interno): " + " · ".join(f"{k}={v:.2f}" for k, v in ctrl_ref.items())]
    texto = "\n".join(lineas)
    print(texto)
    salida = RAIZ / "benchmark/results/comparacion_interna.md"
    salida.write_text("# Comparación interna de candidates\n\n" + texto + "\n", encoding="utf-8")
    print("\nguardado en", salida.relative_to(RAIZ))


if __name__ == "__main__":
    main()
