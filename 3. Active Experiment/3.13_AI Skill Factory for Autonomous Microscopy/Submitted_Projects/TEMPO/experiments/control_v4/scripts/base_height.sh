#!/bin/bash
set -e
run(){ bash experiments/scripts/session.sh "$@"; }
run study_more original 11 30 h
run sel_h0 original 31 40 h
