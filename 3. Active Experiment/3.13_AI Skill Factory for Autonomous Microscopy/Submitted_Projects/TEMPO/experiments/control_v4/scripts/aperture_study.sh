#!/bin/bash
set -e
run(){ bash experiments/scripts/session.sh "$@"; }
run h_control_ok original 4 6 h
run sel_h0_ok original 31 40 h
run dev_a0 original 1 6 a
for i in median irls; do run dev_a$i candidates/aperture/$i 1 6 a; done
run sel_a0 original 31 40 a
run sel_a1 candidates/aperture/median 31 40 a
