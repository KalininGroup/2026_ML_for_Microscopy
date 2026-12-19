#!/bin/bash
set -eu
cd "$(dirname "$0")"
local_lean="$HOME/.elan/toolchains/leanprover--lean4---v4.27.0/bin/lean"
if test -x "$local_lean"; then LEAN="${LEAN:-$local_lean}"; else LEAN="${LEAN:-lean}"; fi
"$LEAN" --version
for proof in OneRay.lean Steering.lean; do "$LEAN" -j 1 "$proof";done
