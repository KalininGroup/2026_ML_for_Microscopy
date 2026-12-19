#!/usr/bin/env bash
# Builds the two-page summaries (ES and EN) as PDF. Usage: scripts/construir_resumenes.sh
# Format: letter, 10 pt, DejaVu Serif, 1.6 cm margins.
set -euo pipefail
cd "$(dirname "$0")/../informes"
P="$HOME/miniconda3/envs/docs/bin/pandoc"
for f in resumen_2paginas summary_2pages_en; do
  lang=es; [ "$f" = summary_2pages_en ] && lang=en
  "$P" "$f.md" -o "$f.pdf" --pdf-engine=/usr/bin/xelatex -V geometry:margin=1.6cm -V fontsize=10pt -V papersize=letter \
       -V mainfont="DejaVu Serif" -V lang=$lang
  echo "$f.pdf: $(pdfinfo "$f.pdf" | awk '/Pages/{print $2}') páginas"
done
