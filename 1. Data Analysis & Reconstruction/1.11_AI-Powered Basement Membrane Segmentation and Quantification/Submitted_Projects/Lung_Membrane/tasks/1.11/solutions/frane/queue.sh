#!/bin/sh
# waits for the running U-Net, then trains the next models one at a time
cd "$(dirname "$0")/.."; export PYTORCH_ENABLE_MPS_FALLBACK=1
while pgrep -f "name_guard|train.py --model unet34 --steps 600 --seed 0" >/dev/null; do sleep 10; done
.venv/bin/python -u bm111/train.py --model dino_s --bs 8 --crop 256 --steps 500 --selftrain 250 --seed 0 --name dino_s_self > bm111/dino_s_self.log 2>&1
.venv/bin/python -u bm111/train.py --model unet34 --steps 600 --selftrain 300 --seed 1 --name unet34_self > bm111/unet34_self.log 2>&1
grep -hE "^(dino|unet).*\{'dice'|Error" bm111/dino_s_self.log bm111/unet34_self.log
