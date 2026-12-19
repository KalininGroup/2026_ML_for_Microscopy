#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
unset EDMORE ANTHROPIC_API_KEY
source "${PROJECT:-../PortableReview}/env.sh"
mkdir -p ../control-cache
name=$1
log=experiments/logs/$name.log
test ! -e "$log"
exec > "$log" 2>&1
server=$(mktemp ../control-cache/twin.XXXXXX)
(cd "$EDMORE/vendor/talos-twin"; exec python -m tem_twin3 --port 7536 --link-port 8796 --engine python --no-browser --no-workbench) >"$server" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..120}; do
 kill -0 "$pid" || { tail "$server";exit 1; }
 if grep -q 'Twin ready at' "$server"; then
    python experiments/scripts/observe.py "$@"
    exit
 fi
 sleep 1
done
exit 1
