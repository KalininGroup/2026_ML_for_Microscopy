#!/usr/bin/env bash
# Uso: agente/run.sh <solucion.py> [opciones de mlm3.gui_agent]  (con puertos propios: ver banco.py)
H="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$(cygpath -w "$H/MLM3_Challenges")" EDMORE="$(cygpath -w "$H/EDMORE")" \
  PLAYWRIGHT_BROWSERS_PATH="$(cygpath -w "$H/.browsers")" TEM_TWIN_WAVE_CACHE=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1 PYTHONUNBUFFERED=1
cd "$H/agente" && exec "$H/.venv/Scripts/python" banco.py "$@"
