# -*- coding: utf-8 -*-
"""v3, paso final: puntua los ejemplos y arma submission_v3/. Misma logica que armar_v2.py.

  python3 -I v3_hmm/armar_v3.py [--solo-evaluar] [--calibrar-fino] [--v2 salidas/v3] [--entrega submission_v3]

Es armar_v2.main() con otros valores por defecto (lee salidas/v3, escribe submission_v3/ y
salidas/v3/resumen_v2.json). Los factores de calibracion se recalculan con los ejemplos v3.
"""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "v2_hmm"))
import armar_v2  # noqa: E402

if __name__ == "__main__":
    if "--v2" not in sys.argv:
        sys.argv += ["--v2", str(BASE / "salidas" / "v3")]
    if "--entrega" not in sys.argv:
        sys.argv += ["--entrega", str(BASE / "submission_v3")]
    armar_v2.main()
