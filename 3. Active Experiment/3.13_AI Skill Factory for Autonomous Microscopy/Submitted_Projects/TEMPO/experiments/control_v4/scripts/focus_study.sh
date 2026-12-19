#!/bin/bash
set -e
run(){ bash experiments/scripts/session.sh "$@"; }
run dev_f0 original 1 6 f
for i in 9 11 13 15;do run dev_f$i candidates/autofocus/n$i 1 6 f;done
run sel_f0 original 31 40 f
run sel_f13 candidates/autofocus/n13 31 40 f
