#!/bin/bash
set -e
run(){ bash experiments/scripts/session.sh "$@"; }
run sel_h0_repeat original 31 40 h
run h_control original 4 6 h
for i in A B C D E; do
 run "test_h$i" candidates/height/$i 4 6 h
done
run dev_hE candidates/height/E 1 10 h
run sel_hE candidates/height/E 31 40 h
