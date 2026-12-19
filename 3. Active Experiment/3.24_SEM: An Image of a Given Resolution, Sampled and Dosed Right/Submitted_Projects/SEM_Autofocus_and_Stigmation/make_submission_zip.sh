#!/usr/bin/env bash
# Build the submission archive: the committed repository (HEAD) plus the video.
# Usage: ./make_submission_zip.sh [OUT.zip]        (PYTHON=... to choose the interpreter for the tests)
# Contents: every tracked file at HEAD (as on GitHub) + docs/video/MIC-challenge-3-24_Video.mp4.
# Local-only files (REVIEW_NOTES.md, runs/, untracked files) are never included.
set -euo pipefail
cd "$(dirname "$0")"

NAME=MIC-challenge-3-24
VIDEO=docs/video/MIC-challenge-3-24_Video.mp4
PYTHON=${PYTHON:-python3}
OUT=${1:-../${NAME}_submission.zip}

[ -f "$VIDEO" ] || { echo "missing $VIDEO" >&2; exit 1; }
if ! git diff --quiet HEAD -- || [ -n "$(git ls-files --others --exclude-standard)" ]; then
  echo "warning: uncommitted changes are NOT in the zip (it packs HEAD):" >&2
  git status --short >&2
fi

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
git archive --format=zip --prefix="$NAME/" -o "$TMP/a.zip" HEAD
mkdir -p "$TMP/$NAME/docs/video"; cp "$VIDEO" "$TMP/$NAME/$VIDEO"
(cd "$TMP" && zip -q -0 a.zip "$NAME/$VIDEO")   # mp4 is already compressed: store it
rm -f "$OUT"; mv "$TMP/a.zip" "$OUT"

# checks
L=$(unzip -Z1 "$OUT")
grep -q "^$NAME/$VIDEO$" <<<"$L" || { echo "video missing in zip" >&2; exit 1; }
for f in MIC-challenge-3-24_Report.pdf README.md docs/video/MIC-challenge-3-24_Video.srt; do
  grep -q "^$NAME/$f$" <<<"$L" || { echo "$f missing in zip" >&2; exit 1; }
done
if grep -q -i "REVIEW_NOTES" <<<"$L"; then echo "REVIEW_NOTES in zip!" >&2; exit 1; fi
unzip -tq "$OUT" >/dev/null

# unpack and test what was packed
X="$TMP/x"; unzip -q "$OUT" -d "$X"
ffprobe -v error -show_entries stream=codec_type -of csv=p=0 "$X/$NAME/$VIDEO" | sort | tr '\n' ' ' \
  | grep -q "audio subtitle video" || { echo "video lacks audio or subtitle track" >&2; exit 1; }
[ "$(pdfinfo "$X/$NAME/MIC-challenge-3-24_Report.pdf" | awk '/^Pages/{print $2}')" = 2 ] || { echo "MIC-challenge-3-24_Report.pdf is not 2 pages" >&2; exit 1; }
(cd "$X/$NAME" && MPLCONFIGDIR="$TMP/mpl" NUMBA_CACHE_DIR="$TMP/numba" PYTHONDONTWRITEBYTECODE=1 \
   "$PYTHON" -m unittest discover -s tests >"$TMP/tests.log" 2>&1) \
  || { tail -20 "$TMP/tests.log" >&2; echo "tests fail in the unpacked zip" >&2; exit 1; }
echo "tests in unpacked zip: $(grep -E '^Ran ' "$TMP/tests.log")"
echo "$OUT: $(grep -c . <<<"$L") files, $(du -h "$OUT" | cut -f1), commit $(git rev-parse --short HEAD)"
