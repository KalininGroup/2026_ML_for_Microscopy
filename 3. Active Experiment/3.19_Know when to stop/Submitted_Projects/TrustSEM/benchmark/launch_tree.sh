#!/usr/bin/env bash
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
# Usage: benchmark/launch_tree.sh <modelo> <nombre> <rama A|B|C> [variante]   (from the project root)
cd "$(dirname "$0")/.." || exit 1
[ -n "$3" ] || { echo "uso: $0 <modelo> <nombre> <A|B|C> [variante]"; exit 1; }
mkdir -p "borradores/arbol_$2"
echo "=== $2 · rama $3 · $1 · $(date +%H:%M:%S) ==="
timeout 3900 ~/.local/bin/opencode run -m "$1" ${4:+--variant "$4"} \
  "Tu nombre es $2 y tu rama inicial es la $3. Sigue el archivo adjunto. $AVISO" -f benchmark/CHALLENGE-3.19.md -f benchmark/PROMPT-TREE.md < /dev/null 2>&1 \
  | tee "borradores/arbol_$2/salida.log"
echo "=== fin $2 · $(date +%H:%M:%S) ==="
