"""Señal 1 del PREREGISTRO.md raíz: 'testigo' sobre B. Ver fable_senales.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fable_senales  # noqa: E402

Metodo = fable_senales.crear("testigo")
