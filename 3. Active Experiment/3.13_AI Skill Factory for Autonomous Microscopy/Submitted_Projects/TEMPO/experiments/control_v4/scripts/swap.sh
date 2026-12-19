#!/bin/bash
set -e
run(){ bash experiments/scripts/session.sh "$@"; }
run only_h candidates/height/E2 4 6 fhapr
run only_a candidates/aperture/median 4 6 fhapr
run only_f candidates/autofocus/adaptive 4 6 fhapr
