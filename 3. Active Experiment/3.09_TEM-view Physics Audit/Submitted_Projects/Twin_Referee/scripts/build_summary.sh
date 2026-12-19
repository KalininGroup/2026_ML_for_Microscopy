#!/bin/sh
# Rebuilds docs/summary.pdf from docs/summary.md (needs pandoc and xelatex). The figure is inserted before "Finding 1 also puts".
set -e
cd "$(dirname "$0")/../docs"
python3 - <<'PY'
import pathlib
s = pathlib.Path("summary.md").read_text()
s = s.replace("\nFinding 1 also puts", "\n![Every standard experiment on both twins, each scaled so that its law's allowed range runs from 0 to 1.](verdicts.png){width=84%}\n\nFinding 1 also puts")
pathlib.Path("summary_build.md").write_text(s)
PY
pandoc summary_build.md -o summary.pdf --pdf-engine=xelatex -H summary_head.tex -V fontsize=9pt -V colorlinks=true -V linkcolor=blue
pdfinfo summary.pdf 2>/dev/null | grep Pages || true
