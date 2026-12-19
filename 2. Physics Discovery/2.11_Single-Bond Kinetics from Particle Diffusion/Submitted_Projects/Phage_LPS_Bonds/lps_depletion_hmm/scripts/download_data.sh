#!/usr/bin/env bash
# Download, verify and extract the challenge 2.11 dataset from Zenodo.
#
#   bash scripts/download_data.sh            # download (if missing), verify MD5, extract
#   bash scripts/download_data.sh --verify   # only check the MD5 of the local archive and the extraction
#
# Record: Conca, D. V., & Bally, M. (2026). Questions Hackaton December 2026 [Data set]. Zenodo.
#         https://doi.org/10.5281/zenodo.24957323  (v0, licence CC BY 4.0)
# Of the two archives in the record, challenge 2.11 uses only Phage_tracking_kinetics_hackaton.zip.
# The other one (SARS2_surface_dynamics_hackathon.zip) belongs to challenge 1.26.
#
# Layout after a successful run (data/ is git-ignored):
#   data/raw/Phage_tracking_kinetics_hackaton.zip        the archive, as published
#   data/raw/Phage_tracking_kinetics_hackaton/public/    the extracted tree (read-only by convention)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$REPO_ROOT/data/raw"
NAME="Phage_tracking_kinetics_hackaton"
ZIP="$RAW/$NAME.zip"
URL="https://zenodo.org/api/records/24957323/files/$NAME.zip/content"
MD5_EXPECTED="16cca1c05ed7f1a813003d18117a3ddb"
SIZE_EXPECTED=636623776       # bytes, from the Zenodo API
MEMBERS_EXPECTED=176          # ZIP entries, directories included (checked 2026-12-15)

verify_zip() {
  if [[ ! -s "$ZIP" ]]; then
    echo "MISSING: $ZIP (run: bash scripts/download_data.sh)"
    return 1
  fi
  local size md5
  size=$(stat -c %s "$ZIP")
  if [[ "$size" -ne "$SIZE_EXPECTED" ]]; then
    echo "SIZE MISMATCH: $size bytes, expected $SIZE_EXPECTED"
    return 1
  fi
  md5=$(md5sum "$ZIP" | cut -d' ' -f1)
  if [[ "$md5" != "$MD5_EXPECTED" ]]; then
    echo "MD5 MISMATCH: $md5, expected $MD5_EXPECTED"
    return 1
  fi
  echo "OK  $NAME.zip  ($size bytes, md5 $md5, matches Zenodo v0)"
}

verify_extraction() {
  local dir="$RAW/$NAME"
  if [[ ! -d "$dir/public" ]]; then
    echo "NOT EXTRACTED: $dir/public"
    return 1
  fi
  # Directories plus files on disk must equal the ZIP entry count (176 = 166 files + 10 dirs,
  # the top-level folder included, which `find` also lists).
  local n_disk
  n_disk=$(find "$dir" | wc -l)
  if [[ "$n_disk" -ne "$MEMBERS_EXPECTED" ]]; then
    echo "EXTRACTION INCOMPLETE: $n_disk entries on disk, expected $MEMBERS_EXPECTED"
    return 1
  fi
  echo "OK  extracted tree $dir ($n_disk entries)"
}

if [[ "${1:-}" == "--verify" ]]; then
  status=0
  verify_zip || status=1
  verify_extraction || status=1
  exit $status
fi

mkdir -p "$RAW"

if [[ -s "$ZIP" ]] && verify_zip >/dev/null; then
  echo "Archive already present and verified."
else
  # A complete partial download (same size) is only promoted if its MD5 matches.
  if [[ -s "$ZIP.part" && "$(stat -c %s "$ZIP.part")" -eq "$SIZE_EXPECTED" ]]; then
    echo "Found a complete $NAME.zip.part; checking it before use."
  else
    echo "Downloading $NAME.zip (~637 MB) from Zenodo (resumes a partial download)..."
    curl -L --fail --retry 3 -C - -o "$ZIP.part" "$URL"
  fi
  md5_part=$(md5sum "$ZIP.part" | cut -d' ' -f1)
  if [[ "$md5_part" != "$MD5_EXPECTED" ]]; then
    echo "MD5 MISMATCH on the download: $md5_part, expected $MD5_EXPECTED. Kept as $ZIP.part."
    exit 1
  fi
  mv "$ZIP.part" "$ZIP"
  verify_zip
fi

if verify_extraction >/dev/null 2>&1; then
  echo "Already extracted."
else
  if [[ -e "$RAW/$NAME" ]]; then
    echo "ERROR: $RAW/$NAME exists but is incomplete. Inspect it by hand; this script never deletes raw data."
    exit 1
  fi
  echo "Extracting to $RAW/$NAME ..."
  "$(bash "$REPO_ROOT/scripts/env_python.sh")" -I -c "
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
bad = z.testzip()
if bad: raise SystemExit(f'CRC error in {bad}')
z.extractall(sys.argv[2])
print(f'{len(z.infolist())} entries extracted, CRC OK')
" "$ZIP" "$RAW"
  # Read-only by convention; make it read-only on disk as well.
  chmod -R a-w "$RAW/$NAME"
  verify_extraction
fi
