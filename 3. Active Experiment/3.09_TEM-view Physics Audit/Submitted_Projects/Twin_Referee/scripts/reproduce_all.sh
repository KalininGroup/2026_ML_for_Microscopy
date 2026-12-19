#!/bin/sh
# Runs the seven short reproductions on an unmodified TEM-view and shows what each prints.
cd "$(dirname "$0")/.."
export TEMVIEW_ROOT="${TEMVIEW_ROOT:-$PWD/external/TEM-view}"
export PYTHONPATH="${TEMVIEW_KIT:-$PWD/external/TEM-view-hackathon-2026}/kit"
for f in findings/reproduce/*.py; do echo "== $f"; python3 "$f"; done
