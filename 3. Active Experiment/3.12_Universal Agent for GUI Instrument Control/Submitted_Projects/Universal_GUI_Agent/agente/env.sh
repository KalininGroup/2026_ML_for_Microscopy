H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$(cygpath -w "$H/MLM3_Challenges")" EDMORE="$(cygpath -w "$H/EDMORE")" \
  PLAYWRIGHT_BROWSERS_PATH="$(cygpath -w "$H/.browsers")" TEM_TWIN_WAVE_CACHE=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1
PY="$H/.venv/Scripts/python"
