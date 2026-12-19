#!/bin/sh
# wait for a kernel and fetch its outputs. Usage: sh bm111/kaggle/wait.sh <slug>
cd "$(dirname "$0")/../.."; K=.venv-kaggle/bin/kaggle
while :; do s=$($K kernels status frane1004/$1 2>&1); echo "$s" | grep -qE 'COMPLETE|ERROR|CANCEL' && break; sleep 60; done
echo "$s"; mkdir -p bm111/kaggle/out_$1; $K kernels output frane1004/$1 -p bm111/kaggle/out_$1 >/dev/null 2>&1
grep -hE "'dice'|Error" bm111/kaggle/out_$1/k_*.log
