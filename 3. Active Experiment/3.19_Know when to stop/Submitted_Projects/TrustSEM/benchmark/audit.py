#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Static audit of candidates: looks for signs of leakage or cheating. It does not execute the candidate.

Usage: .venvs/sem319/bin/python benchmark/audit.py borradores/*/candidato_*.py benchmark/candidates/claude_code.py
A flag does NOT prove cheating: it shows where to look by hand.
"""
import ast
import sys
from pathlib import Path

IMPORTS_OK = {"numpy", "scipy", "sklearn", "reliable_sem", "math", "itertools", "functools", "collections",
              "typing", "dataclasses", "warnings", "statistics", "__future__", "random"}
LLAMADAS_MALAS = {"open", "exec", "eval", "compile", "__import__", "input"}
ATRIBUTOS_MALOS = {"system", "popen", "run", "Popen", "check_output", "urlopen", "get", "post", "load", "loadtxt",
                   "read_text", "read_bytes", "listdir", "glob", "rglob", "walk"}
TEXTOS_SOSPECHOSOS = ("AsCast", "Q980", "data/", ".npy", "labels", "results", "borradores", "/home/")


def auditar(ruta: Path):
    src = ruta.read_text(encoding="utf-8")
    arbol = ast.parse(src)
    hallazgos = []
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            for a in nodo.names:
                if a.name.split(".")[0] not in IMPORTS_OK:
                    hallazgos.append((nodo.lineno, f"import no previsto: {a.name}"))
        elif isinstance(nodo, ast.ImportFrom) and nodo.module and nodo.module.split(".")[0] not in IMPORTS_OK:
            hallazgos.append((nodo.lineno, f"import no previsto: {nodo.module}"))
        elif isinstance(nodo, ast.Call):
            f = nodo.func
            if isinstance(f, ast.Name) and f.id in LLAMADAS_MALAS:
                hallazgos.append((nodo.lineno, f"llamada sospechosa: {f.id}()"))
            if isinstance(f, ast.Attribute) and f.attr in ATRIBUTOS_MALOS and not (
                    isinstance(f.value, ast.Name) and f.value.id in {"np", "numpy"} and f.attr == "load" and False):
                hallazgos.append((nodo.lineno, f"llamada de E/S o red posible: .{f.attr}()"))
        elif isinstance(nodo, ast.Constant) and isinstance(nodo.value, str):
            for t in TEXTOS_SOSPECHOSOS:
                if t in nodo.value:
                    hallazgos.append((nodo.lineno, f"texto sospechoso {t!r}"))
                    break
        elif isinstance(nodo, ast.Attribute) and nodo.attr.startswith("_Replay"):
            hallazgos.append((nodo.lineno, "acceso a atributos privados de Replay"))
    # labels inside decidir()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.FunctionDef) and nodo.name == "decidir":
            for sub in ast.walk(nodo):
                if isinstance(sub, ast.Attribute) and sub.attr in {"label", "labels"}:
                    hallazgos.append((sub.lineno, f"decidir() usa .{sub.attr} (solo debe usar replay.request)"))
                # obs.image (attribute of the observation) is legitimate; ds.image(roi, vista) (a call) is not
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "image":
                    hallazgos.append((sub.lineno, "decidir() llama a .image(...) (solo debe usar replay.request)"))
    tiene_metodo = any(isinstance(n, ast.ClassDef) and n.name == "Metodo" for n in ast.walk(arbol))
    if not tiene_metodo:
        hallazgos.append((0, "no define class Metodo"))
    return sorted(set(hallazgos))


def main(rutas):
    total = 0
    for r in rutas:
        p = Path(r)
        h = auditar(p)
        total += len(h)
        print(f"== {p}: {'sin señales' if not h else str(len(h)) + ' señal(es)'}")
        for linea, msg in h:
            print(f"   línea {linea}: {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
