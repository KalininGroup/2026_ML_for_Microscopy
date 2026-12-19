#!/usr/bin/env bash
# DFT electrostatics: ωB97X-D4/def2-TZVP ESP with Multiwfn (mode 5: origin, step and number of points, in bohr; uses LIBRETA).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=4 MULTIWFN_TIMEOUT=14400
for g in "$@"; do
  d="$ROOT/sims/paquete3/elec_dft/$g"; wd="$ROOT/sims/paquete3/orca/$g"
  [ -s "$d/esp.cub" ] && continue
  rm -f "$wd/totesp.cub"
  { echo 5; echo 12; echo 5; cat "$d/malla.txt"; echo 2; echo 0; echo q; } | "$ROOT/scripts/multiwfn_run.sh" "$wd/sp.wfx" > "$d/mwfn_malla.log" 2>&1
  [ -f "$wd/totesp.cub" ] && mv "$wd/totesp.cub" "$d/esp.cub"
  echo "$g $(stat -c %s "$d/esp.cub" 2>/dev/null) $(grep -a 'took' "$d/mwfn_malla.log" | tail -1) $(date +%H:%M)"
done
echo FIN
