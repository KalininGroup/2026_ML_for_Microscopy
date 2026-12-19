#!/bin/sh
# sh real.sh <level> <seed> [guis...]   (the real detector on development layouts; not a scored run)
cd "$(dirname "$0")"; L=$1; S=$2; shift 2; export PYTHONPATH=$HOME/mic-agents/MLM3_Challenges EDMORE=$HOME/mic-agents/EDMORE GUI312_VERBOSE=1 ${DEV:-}
PYTHONWARNINGS=ignore caffeinate -i $HOME/mic-agents/.venv/bin/python -m mlm3.gui_agent agent.py --no-start --level $L --seed $S --placements ${P:-1} --guis ${*:-sem tem300 tem200} --out /tmp/real_${L}_$S
