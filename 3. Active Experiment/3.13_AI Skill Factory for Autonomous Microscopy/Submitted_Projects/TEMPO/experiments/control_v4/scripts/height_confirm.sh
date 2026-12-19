#!/bin/bash
set -e
run(){ bash experiments/scripts/session.sh "$@"; }
run dev_hE2 candidates/height/E2 1 10 h
run more_hE2 candidates/height/E2 11 30 h
run sel_hE2 candidates/height/E2 31 40 h
run repeat_hE2 candidates/height/E2 4 6 h
