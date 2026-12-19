#!/bin/sh
# Rebuilds docs/summary.pdf from docs/summary.md (needs pandoc and xelatex).
set -e
cd "$(dirname "$0")/../docs"
pandoc summary.md -o summary.pdf --pdf-engine=xelatex -H summary_head.tex -V fontsize=9pt -V colorlinks=true -V linkcolor=blue
pdfinfo summary.pdf 2>/dev/null | grep Pages || true
