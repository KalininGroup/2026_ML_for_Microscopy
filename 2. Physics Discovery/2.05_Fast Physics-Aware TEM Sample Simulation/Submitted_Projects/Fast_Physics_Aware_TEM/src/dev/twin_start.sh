# start the logging twin headless on this node; returns when it is ready
export PLAYWRIGHT_BROWSERS_PATH=$HK/pw TEM_TWIN_WAVE_CACHE=1 TWLOG=${TWLOG:-$HK/logs/twlog_${SLURM_JOB_ID}.jsonl}
export PYTHONPATH=$EDMORE/vendor/talos-twin:$PYTHONPATH; : > $TWLOG
export TWPORT=$((20000 + (SLURM_JOB_ID % 4000) * 10))
TL=$HK/logs/twin_${SLURM_JOB_ID}.txt
(cd $EDMORE/vendor/talos-twin; nohup python $HK/work/dev/twin_log.py > $TL 2>&1 < /dev/null &)
for i in $(seq 1 120); do sleep 2; grep -q "Twin ready" $TL 2>/dev/null && break; done; sleep 3
