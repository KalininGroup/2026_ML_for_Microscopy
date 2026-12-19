#!/bin/sh
# GPU queue: waits for the STEM model, then trains ensemble members 2-3 and the temporal model.
cd "$(dirname "$0")/.."
while pgrep -f "src/train.py stem_v2" >/dev/null; do sleep 3; done
.venv/bin/python src/train.py sicm_v2b sicm 36 4 32 logmse sicmB > logs/train_sicm_v2b.log 2>&1
.venv/bin/python src/train.py sicm_v2c sicm 36 5 32 logmse sicmB > logs/train_sicm_v2c.log 2>&1
.venv/bin/python src/train_t.py temporal_v1 sicm_v2 25 6 > logs/train_temporal_v1.log 2>&1
