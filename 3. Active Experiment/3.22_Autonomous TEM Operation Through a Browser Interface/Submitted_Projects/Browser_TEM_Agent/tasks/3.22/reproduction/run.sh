#!/usr/bin/env bash
# Optional live simulator session. All actions target a new virtual display.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
case "${1:-}" in
    candidate) driver=operator_agent.py ;;
    revised) driver=revised.py ;;
    *) echo "Use candidate or revised, a new output directory and a start in nm" >&2; exit 2 ;;
esac
case "${3:-}" in -20|35|45|-100|60) ;; *) echo "Unknown start" >&2; exit 2 ;; esac
for cmd in xvfb-run xdotool tesseract "${CHROME:-chromium}" python3; do command -v "$cmd" >/dev/null; done
mkdir -- "$2"
out=$(realpath "$2")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=
xvfb-run -a -s '-screen 0 1280x800x24 -nolisten tcp' bash -eu -c '
    export TEM_DISPLAY="$DISPLAY"
    [[ "$(xdotool getdisplaygeometry)" = "1280 800" ]]
    "${CHROME:-chromium}" --user-data-dir="$2/profile" --no-first-run --no-default-browser-check \
        --disable-sync --use-gl=angle --use-angle=gl --kiosk --window-position=0,0 \
        --window-size=1280,800 --app="https://cab-ucf.github.io/tem/#03-au-hrtem" >"$2/browser.log" 2>&1 &
    pid=$!
    trap "kill -TERM $pid 2>/dev/null || true" EXIT
    python3 -u "code/$4" "$1" "$2" "$3"
    python3 -c "import json,sys; sys.exit(json.load(open(sys.argv[1]))[\"status\"] != \"verified\")" "$2/result.json"
' -- "$1" "$out" "$3" "$driver"
