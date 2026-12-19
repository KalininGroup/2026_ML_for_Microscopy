#!/usr/bin/env bash
# DFT electrostatics: ωB97X-D4/def2-TZVP ESP (Multiwfn, mode 100: point list in bohr) on the grid of `p17_elec_dft.py puntos`.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=4 MULTIWFN_TIMEOUT=14400
for g in "$@"; do
  d="$ROOT/sims/paquete3/elec_dft/$g"
  [ -s "$d/esp_puntos.txt" ] && continue
  printf "5\n12\n100\n$d/puntos_bohr.txt\n$d/esp_puntos.txt\n0\nq\n" | "$ROOT/scripts/multiwfn_run.sh" "$ROOT/sims/paquete3/orca/$g/sp.wfx" > "$d/mwfn.log" 2>&1
  echo "$g $(head -1 "$d/esp_puntos.txt" 2>/dev/null) $(date +%H:%M)"
done
echo FIN
