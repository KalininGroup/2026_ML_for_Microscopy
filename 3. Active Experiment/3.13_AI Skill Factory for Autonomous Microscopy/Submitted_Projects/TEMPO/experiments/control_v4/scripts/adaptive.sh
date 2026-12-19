#!/bin/bash
set -e
run(){ bash experiments/scripts/session.sh "$@"; }
run dev_fadapt candidates/autofocus/adaptive 1 6 f
run sel_fadapt candidates/autofocus/adaptive 31 40 f
