#!/bin/bash
# Build TEMPO-GITHUB.zip next to the repository (top-level folder TEMPO/), write SHA256SUMS, and verify the archive by
# clean extraction + offline checks. Excludes secrets, virtual environments, caches, run folders and upstream clones.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"; OUT="${ARCHIVE_DIR:-$(dirname "$ROOT")}"
STAGE=$(mktemp -d); d="$STAGE/TEMPO"; mkdir -p "$d"
rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' --exclude='.env' --exclude='*.sqlite3*' --exclude='.git' \
      --exclude='.venv' --exclude='node_modules' --exclude='/upstream' --exclude='/runs' --exclude='/export' --exclude='/stage' \
      --exclude='results/evaluations' --exclude='results/ablation' --exclude='*.aux' --exclude='*.log' --exclude='*.out' "$ROOT/" "$d/"
(cd "$d" && find . -type f ! -name SHA256SUMS ! -path './results/verification_report.json' ! -path './results/compat_report.json' ! -path './results/FROZEN.json' -print0 \
   | sort -z | xargs -0 shasum -a 256 | sed 's#  \./#  #' > SHA256SUMS)
cp "$d/SHA256SUMS" "$ROOT/SHA256SUMS"
rm -f "$OUT/TEMPO-GITHUB.zip"; (cd "$STAGE" && zip -qrX "$OUT/TEMPO-GITHUB.zip" TEMPO)
chk=$(mktemp -d); (cd "$chk" && unzip -q "$OUT/TEMPO-GITHUB.zip")
(cd "$chk/TEMPO" && shasum -a 256 -c SHA256SUMS >/dev/null) && echo "  SHA256SUMS verified after clean extraction ($(wc -l < "$chk/TEMPO/SHA256SUMS") files)"
(cd "$chk/TEMPO" && PYTHONDONTWRITEBYTECODE=1 python3 tools/verify.py --quick > "$STAGE/verify.txt" 2>&1) && echo "  offline verification in the extracted copy: $(tail -1 "$STAGE/verify.txt")" \
   || { echo "  VERIFICATION FAILED"; tail -20 "$STAGE/verify.txt"; exit 1; }
if grep -rIlE "sk-ant-[A-Za-z0-9_-]{20,}" "$chk" >/dev/null; then echo "  possible API key found"; exit 1; fi
if grep -rIlE "[A-Za-z0-9._%+-]+@(gmail\.com|iitk\.ac\.in)" "$chk" >/dev/null; then echo "  personal email address found"; exit 1; fi
rm -rf "$chk" "$STAGE"
echo "built $OUT/TEMPO-GITHUB.zip"
