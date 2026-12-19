#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TEAM_BENCH=1
export SKILL_DIR="${SKILL_DIR:-parallax/experiments/machine_1/fcdd85a6d224a877/generated_skills}"
exec bash run.sh "$@"
