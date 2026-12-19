#!/usr/bin/env bash
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
# Closed sandbox (bubblewrap) so that AIs can run Python with no network, without your home folder and with limits.
#   benchmark/sandbox.sh <nombre> borradores/<nombre>/analisis.py         free analysis (WITHOUT masks)
#   benchmark/sandbox.sh <nombre> banco borradores/<nombre>/candidato.py  internal bench (never the held-out evaluation)
set -o pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
uso(){ echo "uso: benchmark/sandbox.sh <nombre> [banco] borradores/<nombre>/<archivo>.py"; exit 2; }
N="$1"; shift
[[ "$N" =~ ^[a-z0-9_]{1,30}$ ]] || uso
MODO=libre; [ "$1" = banco ] && { MODO=banco; shift; }
S="$1"; [ $# -eq 1 ] || uso
[[ "$S" =~ ^borradores/$N/[A-Za-z0-9_-]+\.py$ ]] || uso
B="$R/borradores/$N"
mkdir -p "$B"
[ ! -L "$B" ] && [ ! -L "$R/$S" ] && [ -f "$R/$S" ] || { echo "caja: no existe o es un enlace: $S"; exit 2; }

T="$R/benchmark"; D="$R/repos/michack3-reliable-sem"
a=(--unshare-all --die-with-parent --new-session --clearenv
   --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64
   --ro-bind-try /etc/ld.so.cache /etc/ld.so.cache --ro-bind-try /etc/alternatives /etc/alternatives
   --proc /proc --dev /dev --tmpfs /tmp
   --ro-bind "$R/.venvs/sem319" "$R/.venvs/sem319" --ro-bind "$T" "$T"
   --ro-bind "$D/src" "$D/src" --ro-bind "$D/data/processed" "$D/data/processed"
   --bind "$B" "$B" --chdir "$R"
   --setenv PATH /usr/bin --setenv HOME /tmp --setenv PYTHONDONTWRITEBYTECODE 1 --setenv MPLBACKEND Agg --setenv EXTRA 0
   --setenv OMP_NUM_THREADS 4 --setenv OPENBLAS_NUM_THREADS 4 --setenv LOKY_MAX_CPU_COUNT 4)
[[ "$SEED" =~ ^[0-9]+$ ]] && a+=(--setenv SEED "$SEED")
# Anything that has already seen the held-out evaluation does not enter the sandbox.
for x in "$T"/results/externo_B_* "$T"/results/externo_mimo_nosup "$T"/results/reproduccion; do [ -d "$x" ] && a+=(--tmpfs "$x"); done
for x in "$T"/HELD-OUT-RESULTS.md "$T"/FINDINGS.md "$T"/CONTEXT.md "$T"/results/externo_resumen.txt; do [ -f "$x" ] && a+=(--ro-bind /dev/null "$x"); done

if [ "$MODO" = libre ]; then
  a+=(--tmpfs "$D/data/processed/labels")
  cmd=("$R/.venvs/sem319/bin/python" "$S")
else
  a+=(--bind "$T/results/intentos.log" "$T/results/intentos.log")
  nombre="${S##*/}"
  cmd=("$R/.venvs/sem319/bin/python" benchmark/harness.py "$S" --interno --salida "borradores/$N/${nombre%.py}")
fi
# Limits for this laptop (16 threads, 15 GB, no swap): sized for 2 or 3 sandboxes at a time.
systemd-run --user --scope -q -p MemoryMax=3500M -p MemorySwapMax=0 -p CPUQuota=400% -- \
  nice -n 5 timeout 900 bwrap "${a[@]}" "${cmd[@]}" 2>&1 | tail -c 6000
rc=${PIPESTATUS[0]}
[ "$rc" -ne 0 ] && echo "caja: terminó con código $rc (124 = más de 15 min; 137 o 143 = sin memoria)"
exit "$rc"
