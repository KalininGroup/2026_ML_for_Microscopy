# Sourced by every job. The Python 3.11 environment (requirements.txt) is kept as ONE tar
# file (VENV_TAR, holding venv/) to spare the scratch file quota, and unpacked on the
# node's local disk. Missing wheels (lightgbm, narwhals, openpyxl, et_xmlfile) are
# installed offline from $MH3/wheels. Module names are cluster specific.
module purge
module load GCCcore/12.3.0 Python/3.11.3
MH3="$SCRATCH/michack3"
V="${TMPDIR:-/tmp}/mh3_venv"
[ -x "$V/venv/bin/python" ] || { mkdir -p "$V" && tar -C "$V" -xf "${VENV_TAR:?set VENV_TAR}"; }
export PATH="$V/venv/bin:$PATH" XDG_CACHE_HOME="${TMPDIR:-/tmp}/mh3_cache" MPLCONFIGDIR="${TMPDIR:-/tmp}/mh3_cache/mpl"
python -m pip install -q --no-index --no-deps --find-links "$MH3/wheels" lightgbm narwhals openpyxl et_xmlfile
export PYTHONPATH="$MH3/code/starter/src"
cd "$MH3/code/solution"
