#!/bin/bash
set -e
run(){ bash experiments/scripts/session.sh "$@"; }
run diag_order original 4 6 fhapr
run iso_first original 6 6 h
run iso_again original 6 6 h
run study_height original 1 10 h
