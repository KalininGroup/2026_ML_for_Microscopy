#!/bin/sh
# On the mini: sh dev.sh <level> <seed> [guis...]   (control-logic test with the development stand-in; not a scored run)
cd "$(dirname "$0")"; L=$1; S=$2; shift 2; export PYTHONPATH=$HOME/mic-agents/MLM3_Challenges EDMORE=$HOME/mic-agents/EDMORE GUI312_VERBOSE=1 ${DEV:-GUI312_DEV=1}
../../.venv/bin/python -m mlm3.gui_agent agent.py --no-start --level $L --seed $S --placements ${P:-1} --guis ${*:-sem tem300 tem200} --out /tmp/dev_$L_$S
