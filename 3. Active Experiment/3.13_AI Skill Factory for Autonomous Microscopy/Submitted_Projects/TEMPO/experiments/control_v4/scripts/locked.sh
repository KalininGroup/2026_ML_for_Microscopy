#!/bin/bash
set -eo pipefail
bash experiments/scripts/regression.sh
bash experiments/scripts/swap.sh
