#!/bin/sh
# Kaggle status for any machine with uv and a Kaggle login. When the run is finished it also downloads the results and prints scores.
# Usage (from bio-seg/): sh bm111/kaggle/check.sh [kernel-slug]
cd "$(dirname "$0")/../.." || exit 1; S=${1:-bm111-main}; K="uvx -q --python 3.12 --with six kaggle"
st=$($K kernels status frane1004/$S 2>&1); echo "$st"
case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) ;; *) exit 0;; esac
O=bm111/kaggle/out_$S; mkdir -p $O bm111/out bm111/cache; $K kernels output frane1004/$S -p $O >/dev/null 2>&1
for f in $O/k_*.json; do [ -f "$f" ] && cp "$f" bm111/out/; done; for f in $O/prob_k_*.npz; do [ -f "$f" ] && cp "$f" bm111/cache/; done
grep -hE "'dice'|Error" $O/k_*.log
