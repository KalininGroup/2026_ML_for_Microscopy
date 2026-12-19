#!/usr/bin/env bash
# Run one pipeline script, logging to logs/<script>.log
# Usage: bash run.sh scripts/run_stageX.py [args...]
cd "$(dirname "$0")"; mkdir -p logs
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
name=$(basename "$1" .py)
${PYBIN:-python} "$@" > "logs/${name}.log" 2>&1
echo "exit $? -> logs/${name}.log"
