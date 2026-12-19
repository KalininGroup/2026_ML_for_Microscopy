#!/usr/bin/env bash
# Overnight chain: waits for the running test-split job, then evaluates the FROZEN method
# on the synthetic test split and on the experimental images, then runs the extra sigma arms.
# Run inside tmux:  bash ours/overnight.sh
# Each step logs to outputs/ours/logs/; a failed step does not stop the later ones.

cd ~/michack3-trustworthy-atoms || exit 1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate atoms
mkdir -p outputs/ours/logs
LOG=outputs/ours/logs/overnight_status.txt
echo "started $(date)" > "$LOG"

step () {  # step <name> <command...>
    local name=$1; shift
    echo "[$(date +%H:%M)] START $name" | tee -a "$LOG"
    if "$@" > "outputs/ours/logs/$name.txt" 2>&1; then
        echo "[$(date +%H:%M)] OK    $name" | tee -a "$LOG"
    else
        echo "[$(date +%H:%M)] FAIL  $name  (see outputs/ours/logs/$name.txt)" | tee -a "$LOG"
    fi
}

# 0. frozen settings must exist (made by 04_confidence_model.py)
if [ ! -f outputs/ours/frozen/frozen.json ]; then
    echo "outputs/ours/frozen/frozen.json missing: run 04_confidence_model.py first" | tee -a "$LOG"
    exit 1
fi

# 1. wait for the test-split run already going in the other tmux session (run.json is written last)
echo "[$(date +%H:%M)] waiting for outputs/ours/ladder500-test/run.json ..." | tee -a "$LOG"
while [ ! -f outputs/ours/ladder500-test/run.json ]; do sleep 60; done
echo "[$(date +%H:%M)] test-split run finished" | tee -a "$LOG"

# 2. final evaluation on the synthetic test split
step final_ladder_test python ours/05_evaluate_frozen.py --run outputs/ours/ladder500-test \
    --data data/prepared/ladder-500 --split test --out outputs/ours/final-ladder-test

# 3. experimental transfer: run the frozen pipeline once on the 10 experimental images
step experimental_run python ours/trustatoms.py --data data/prepared/experimental --split test \
    --out outputs/ours/experimental --enhancers raw,gauss1,bm3d
step final_experimental python ours/05_evaluate_frozen.py --run outputs/ours/experimental \
    --data data/prepared/experimental --split test --out outputs/ours/final-experimental

# 4. extra smoothing arms on the test split, for the sigma trade-off figure (about 30-40 min)
step sigma_arms_test python ours/trustatoms.py --data data/prepared/ladder-500 --split test \
    --out outputs/ours/ladder500-test-sigma --enhancers gauss0.5,gauss1.5,gauss2

echo "[$(date +%H:%M)] ALL DONE" | tee -a "$LOG"
