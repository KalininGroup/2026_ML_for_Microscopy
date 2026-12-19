"""Comprobación rápida del entorno de automatic_alignment.

No crea una columna ni adquiere imágenes. Verifica las dependencias Python,
el harness oficial ``mlm3.column_oracle`` y el modelo público de EDMORE.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys


PACKAGES = ("numpy", "scipy", "numba", "yaml", "h5py", "matplotlib", "pytest")

# Commits used for the published result (see scripts/setup.sh).
PINNED = {
    "MLM3_CHALLENGES": "7043f1dde98d5efa0c4d75bc4a541c51acc56750",
    "EDMORE": "82263a15a1d7be477c970e7fa24680b154ec2aea",
}


def _git_commit(path: str) -> str:
    try:
        result = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10)
        return result.stdout.strip() or "desconocido"
    except Exception:                                    # pragma: no cover
        return "desconocido"


def main() -> None:
    print(f"Python {sys.version.split()[0]}: {sys.executable}")
    for name in PACKAGES:
        module = importlib.import_module(name)
        print(f"  {name:12s} {getattr(module, '__version__', 'OK')}")

    from mlm3 import _emtwin
    from mlm3.column_oracle import ColumnOracle
    from mlm3.column_oracle.identifiability import NominalModel, default_design, fisher
    from mlm3.column_oracle.score import score

    emtwin = _emtwin.load()
    print(f"  emtwin       {getattr(emtwin, '__version__', 'OK')}")
    print(f"  ColumnOracle {ColumnOracle.__module__}")
    print(f"  Diseños      L1={len(default_design('L1'))}, "
          f"L2={len(default_design('L2'))}, L3={len(default_design('L3'))}")
    print(f"  API solver   NominalModel={NominalModel.__name__}, "
          f"fisher={fisher.__name__}, score={score.__name__}")

    for name, pin in PINNED.items():
        root = os.environ.get(name)
        if not root:
            continue
        commit = _git_commit(root)
        mark = "pin correcto" if commit == pin else f"pin publicado {pin[:7]}"
        print(f"  {name:13s} {root} ({commit[:7]}, {mark})")
    print("Entorno verificado correctamente.")


if __name__ == "__main__":
    main()
