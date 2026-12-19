#!/usr/bin/env bash
# Electron density and Laplacian cubes (Multiwfn) for the variants with DFT.
# Usage: scripts/p8_cubos_densidad.sh        Resumable: skips what already exists.
# Multiwfn menu: 5 = grid; 1 = density or 3 = Laplacian; 2 = medium quality; 2 = export cube; 0, q = quit.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=4 MULTIWFN_TIMEOUT=3000
for g in H NH2 OH SH; do
  wd="$ROOT/sims/paquete3/orca/$g"
  [ -f "$wd/sp.wfx" ] || { echo "$g: falta sp.wfx"; continue; }
  if [ ! -f "$wd/density.cub" ]; then
    printf '5\n1\n2\n2\n0\nq\n' | "$ROOT/scripts/multiwfn_run.sh" "$wd/sp.wfx" > "$wd/mwfn_densidad.log" 2>&1
    echo "$g densidad: $(ls -la "$wd/density.cub" 2>/dev/null | awk '{print $5}') bytes"
  fi
  if [ ! -f "$wd/laplacian.cub" ]; then
    rm -f "$wd/lapl.cub" "$wd/laplacian.cub"
    printf '5\n3\n2\n2\n0\nq\n' | "$ROOT/scripts/multiwfn_run.sh" "$wd/sp.wfx" > "$wd/mwfn_laplaciano.log" 2>&1
    f=$(ls -t "$wd"/*.cub 2>/dev/null | grep -v density.cub | head -1); [ -n "$f" ] && [ "$f" != "$wd/laplacian.cub" ] && mv "$f" "$wd/laplacian.cub"
    echo "$g laplaciano: $(ls -la "$wd/laplacian.cub" 2>/dev/null | awk '{print $5}') bytes"
  fi
done
echo FIN
