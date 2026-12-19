#!/usr/bin/env bash
# Density and electrostatic potential cubes (Multiwfn) of the known molecules. Resumable.
# Multiwfn menu: 5 = grid; 1 density, 12 total electrostatic potential; 1 = low quality; 2 = export cube.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=4 MULTIWFN_TIMEOUT=5400
for m in "$@"; do
  wd="$ROOT/sims/paquete4/orca/$m"
  [ -f "$wd/sp.wfx" ] || { echo "$m: falta sp.wfx"; continue; }
  [ -f "$wd/density.cub" ] || { printf '5\n1\n2\n2\n0\nq\n' | "$ROOT/scripts/multiwfn_run.sh" "$wd/sp.wfx" > "$wd/mwfn_densidad.log" 2>&1; echo "$m densidad: $(stat -c %s "$wd/density.cub" 2>/dev/null)"; }
  [ -f "$wd/totesp.cub" ] || { printf '5\n12\n1\n2\n0\nq\n' | "$ROOT/scripts/multiwfn_run.sh" "$wd/sp.wfx" > "$wd/mwfn_esp.log" 2>&1; echo "$m potencial: $(stat -c %s "$wd/totesp.cub" 2>/dev/null)"; }
done
echo FIN
