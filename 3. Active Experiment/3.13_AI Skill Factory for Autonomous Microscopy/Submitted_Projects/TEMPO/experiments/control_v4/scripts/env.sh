root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
base="$root/night/run-AYZwS1"
if [[ -d "$root/upstream/EDMORE" ]]; then
  base="$root/upstream"
fi
export EDMORE="${EDMORE:-$base/EDMORE}"
repo="$base/MLM3_Challenges"
export PYTHONPATH="$root/upstream/MLM3_Challenges" TEM_TWIN_WAVE_CACHE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
source "$repo/.venv/bin/activate"
