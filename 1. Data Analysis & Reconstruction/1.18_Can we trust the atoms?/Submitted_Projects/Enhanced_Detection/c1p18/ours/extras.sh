#!/usr/bin/env bash
# Unattended extension: stress tests + learned (U-Net) enhancer arm.
# Run inside tmux:  bash ~/michack3-trustworthy-atoms/ours/extras.sh
# Every step logs to outputs/ours/logs/extras_<step>.txt; a failed step does not stop later independent steps.
# The frozen main method (outputs/ours/frozen) is never touched: the U-Net arm gets its own frozen-unet.

cd ~/michack3-trustworthy-atoms || exit 1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate atoms
mkdir -p outputs/ours/logs
LOG=outputs/ours/logs/extras_status.txt
EPOCHS=${EPOCHS:-30}
SCENES=${SCENES:-100}
echo "started $(date)" > "$LOG"

step () {  # step <name> <command...>
    local name=$1; shift
    echo "[$(date +%H:%M)] START $name" | tee -a "$LOG"
    if "$@" > "outputs/ours/logs/extras_$name.txt" 2>&1; then
        echo "[$(date +%H:%M)] OK    $name" | tee -a "$LOG"; return 0
    else
        echo "[$(date +%H:%M)] FAIL  $name  (see outputs/ours/logs/extras_$name.txt)" | tee -a "$LOG"; return 1
    fi
}

# 0. environment report
{ echo "--- GPU"; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv 2>&1
  echo "--- disk"; df -h ~ | tail -1
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"; } >> "$LOG" 2>&1

# 1. stress tests with the classical enhancers (independent of everything below; ~5-10 min)
step stress_classical python ours/08_stress_tests.py --data data/prepared/ladder-500 --split test \
    --scenes "$SCENES" --enhancers raw,gauss1,bm3d --out outputs/ours/stress-classical

# 2. training data for the U-Net: the organisers' optional 10k synthetic training set (5.98 GB download)
UNET_OK=1
if [ ! -f data/prepared/training/manifest.csv ]; then
    FREE_GB=$(df -BG --output=avail ~ | tail -1 | tr -dc '0-9')
    if [ "$FREE_GB" -lt 20 ]; then
        echo "only ${FREE_GB} GB free: skipping the U-Net arm (needs ~20 GB)" | tee -a "$LOG"; UNET_OK=0
    else
        step download_training python -m atoms_challenge.cli download --kind training --allow-large || UNET_OK=0
        [ $UNET_OK = 1 ] && { step prepare_training python -m atoms_challenge.cli prepare --kind training --allow-large \
            --source data/raw/dataset.pkl --out data/prepared/training || UNET_OK=0; }
    fi
fi

if [ $UNET_OK = 1 ]; then
    # 3. train (GPU, best held-out epoch kept, hard stop at 90 min) and cache outputs for every image
    step unet_train python ours/07_unet.py train --data data/prepared/training --out outputs/ours/unet \
        --epochs "$EPOCHS" || UNET_OK=0
fi
if [ $UNET_OK = 1 ]; then
    step unet_cache python ours/07_unet.py cache --model outputs/ours/unet/unet.pt \
        --data data/prepared/ladder-500 --data data/prepared/experimental --cache outputs/ours/unet_cache || UNET_OK=0
fi
if [ $UNET_OK = 1 ]; then
    export ATOMS_UNET_CACHE=outputs/ours/unet_cache
    # 4. development: validation run, then choose refinement + fit confidence and FREEZE (separate folder)
    step unet_val python ours/trustatoms.py --data data/prepared/ladder-500 --split validation \
        --out outputs/ours/ladder500-val-unet --enhancers raw,unet
    step unet_freeze env ATOMS_RUN=outputs/ours/ladder500-val-unet ATOMS_FROZEN=outputs/ours/frozen-unet \
        ATOMS_ENHANCERS=raw,unet python ours/04_confidence_model.py
    # 5. held-out evaluation, nothing tuned
    step unet_test python ours/trustatoms.py --data data/prepared/ladder-500 --split test \
        --out outputs/ours/ladder500-test-unet --enhancers raw,unet
    step unet_final_test python ours/05_evaluate_frozen.py --run outputs/ours/ladder500-test-unet \
        --data data/prepared/ladder-500 --split test --out outputs/ours/final-ladder-test-unet --frozen outputs/ours/frozen-unet
    step unet_exp_run python ours/trustatoms.py --data data/prepared/experimental --split test \
        --out outputs/ours/experimental-unet --enhancers raw,unet
    step unet_final_exp python ours/05_evaluate_frozen.py --run outputs/ours/experimental-unet \
        --data data/prepared/experimental --split test --out outputs/ours/final-experimental-unet --frozen outputs/ours/frozen-unet
    step unet_analysis env ATOMS_FROZEN=outputs/ours/frozen-unet ATOMS_EXP_RUN=outputs/ours/experimental-unet \
        ATOMS_TEST_RUN=outputs/ours/ladder500-test-unet ATOMS_OUT=outputs/ours/analysis-06-unet python ours/06_experimental_analysis.py
    # 6. stress tests including the U-Net
    step stress_all python ours/08_stress_tests.py --data data/prepared/ladder-500 --split test \
        --scenes "$SCENES" --enhancers raw,gauss1,bm3d,unet --unet outputs/ours/unet/unet.pt --out outputs/ours/stress
fi

# 7. one report with everything (send this file)
python ours/09_extras_report.py > outputs/ours/extras_report.txt 2>&1
echo "[$(date +%H:%M)] report: outputs/ours/extras_report.txt" | tee -a "$LOG"
echo "[$(date +%H:%M)] ALL DONE" | tee -a "$LOG"
