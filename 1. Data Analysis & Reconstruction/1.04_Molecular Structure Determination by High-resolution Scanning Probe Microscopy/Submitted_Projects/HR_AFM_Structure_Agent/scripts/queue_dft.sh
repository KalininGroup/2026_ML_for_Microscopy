#!/bin/bash
# v1.1 dft electrostatics, queued after the afternoon job (stage C). Dev only, no API calls.
cd "$(dirname "$0")/.."
LOG=results/v1.1/dft_run.log
while pgrep -f "scripts/afternoon_v11.sh" >/dev/null; do sleep 60; done
echo "=== afternoon job gone $(date +%T)" >> $LOG
grep -q "STAGE C done" results/v1.1/afternoon.log || { echo "STAGE C did not finish, not starting" >> $LOG; exit 1; }
set -e
echo "=== DFT variants start $(date +%T)" >> $LOG
python -u scripts/dft_es.py variants >> $LOG 2>&1
echo "=== closed_set_dev es lj dft $(date +%T)" >> $LOG
python -u scripts/closed_set_dev.py --modes es lj dft --tag _dft >> $LOG 2>&1
echo "=== oracle_toat_dev + sites es lj dft $(date +%T)" >> $LOG
python -u scripts/oracle_toat_dev.py --modes es lj dft --tag _dft >> $LOG 2>&1
echo "=== DONE $(date +%T)" >> $LOG
